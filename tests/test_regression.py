"""Regression tests: each one pins a behaviour found in the audit (see skills/audit-and-regression).

Every test below failed on the code before the audit fixes, or locks a rule that must not drift
(acceptance verdict, split leakage, deterministic splits, numeric golden values).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

pytestmark = pytest.mark.regression

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

import sys
from pathlib import Path

import numpy as np

from dlnet import cli, core, export, hparams, hsi_data, jsonsafe, plugins, search
from dlnet.cli_util import EXIT_DATA, CliError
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
    with pytest.raises(ValueError, match="empty"):  # every pixel's 31 x 31 patch crosses a block
        hsi_data.build(cube, gt, split="block", seed=0, patch=31, pca=8, block=200)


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
    out = tmp_path / "o"  # a budget in epochs: with one in seconds a busy machine reached one split
    argv = ["design", "--data", str(hsi_npz), "--split", "block", "--block-size", "8", "--patch",
            "3", "--pca", "8", "--frac", "0.4,0.2,0.4", "--budget", "150ep", "--topk", "1",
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
        mcp_tools._PublicHTTPSHandler, "do_open", lambda self, cls, req, **kw: called.append(cls)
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

    from dlnet import ui_app, ui_server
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
        monkeypatch.setattr(ui_app, "UPLOAD_LIMIT", 5)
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


# ============================================================ jobs / trials / MCP robustness


def _rpc(mid, method, params=None):
    m = {"jsonrpc": "2.0", "id": mid, "method": method}
    if params is not None:
        m["params"] = params
    return m


def test_a_crashing_tool_is_an_error_reply_not_a_hung_client(tmp_path, monkeypatch):
    """An IndexError / AttributeError / ZeroDivisionError / ImportError from an in-process tool escaped
    Protocol._call (only some exception types were caught), so the stdio answer thread died silently
    and the client waited forever. Now: isError with the exception type, on every transport."""
    from dlnet import mcp_server, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        proto = mcp_server.Protocol(svc)
        for exc in (IndexError("x"), AttributeError("y"), ZeroDivisionError("z"), ImportError("w")):

            def boom(*a, _e=exc, **k):
                raise _e

            monkeypatch.setattr(svc, "call", boom)
            r = proto.handle(_rpc(1, "tools/call", {"name": "dlnet_info", "arguments": {}}))
            assert r["result"]["isError"] is True
            assert type(exc).__name__ in r["result"]["content"][0]["text"]
        # any other method cannot raise out of handle() either
        monkeypatch.setattr(svc, "resource_list", boom)
        r = proto.handle(_rpc(2, "resources/list"))
        assert r["error"]["code"] == mcp_server.INTERNAL_ERROR
        note = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}
        monkeypatch.setattr(proto, "_handle", boom)
        assert proto.handle(note) is None
    finally:
        svc.close()


def test_the_stdio_answer_thread_always_replies(tmp_path, monkeypatch):
    """If anything raises while answering a tools/call on its thread, the client still gets a reply."""
    from test_mcp_stdio import Pipe

    from dlnet import mcp_server, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        p = Pipe(svc)

        def boom(*a, **k):
            raise AttributeError("no")

        monkeypatch.setattr(p.proto, "handle", boom)
        p.send(_rpc(7, "tools/call", {"name": "dlnet_info", "arguments": {}}))
        r = p.recv()
        assert r["id"] == 7 and r["error"]["code"] == mcp_server.INTERNAL_ERROR
        p.send(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )  # no id: no reply, no crash
        monkeypatch.undo()
        p.send(_rpc(8, "ping"))
        assert p.recv()["id"] == 8
        p.close()
    finally:
        svc.close()


def test_the_http_handler_answers_an_internal_error(tmp_path, monkeypatch):
    """The HTTP handler has the same last safety net: a JSON-RPC internal error, not a dropped socket."""
    import threading

    from test_mcp_http import TOKEN, Client

    from dlnet import mcp_http, mcp_server, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    httpd = mcp_http.make_server(svc, mcp_http.Config(port=0, token=TOKEN, quiet=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = Client(httpd)
        c.initialize()

        def boom(*a, **k):
            raise AttributeError("no")

        monkeypatch.setattr(mcp_server.Protocol, "handle", boom)
        code, body, _ = c.rpc("tools/call", {"name": "dlnet_info", "arguments": {}}, mid=5)
        assert code == 200 and body["error"]["code"] == mcp_server.INTERNAL_ERROR
        code, body, _ = c.rpc("ping", mid=6)
        assert body["error"]["code"] == mcp_server.INTERNAL_ERROR
    finally:
        monkeypatch.undo()
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_a_job_worker_survives_any_exception_and_finalizes_the_job(tmp_path):
    """_work caught only OSError: a TypeError from _save killed the worker, the job stayed `running`
    and with max_jobs=1 every later job stayed `queued`. An OSError from _save after the child started
    was also reported as 'could not start the job' while the child ran."""
    import sys

    from dlnet import service

    jobs = service.Jobs(service.Workspace(tmp_path / "ws"), max_jobs=1)
    ok = [sys.executable, "-c", "pass"]
    real = jobs._save
    mode = {"fail": None}

    def flaky(j):
        if mode["fail"] and j.status == "running":
            raise mode["fail"]("boom")
        if mode["fail"] and j.status in ("succeeded", "failed") and mode["fail"] is TypeError:
            raise mode["fail"]("boom")
        real(j)

    jobs._save = flaky
    try:
        mode["fail"] = TypeError  # every save of a running or finished job fails
        a = jobs.submit("t", ok)
        assert a.done.wait(30), "the job was never finalized"
        assert a.status in ("succeeded", "failed")
        mode["fail"] = OSError  # only the save after the child started fails
        b = jobs.submit("t", ok)
        assert b.done.wait(30)
        assert b.returncode == 0 and b.status == "succeeded"
        assert "could not start" not in (b.error or "") and "could not save" in (b.error or "")
        mode["fail"] = None
        c = jobs.submit("t", ok)  # the single worker is still alive
        assert c.done.wait(30) and c.status == "succeeded"
    finally:
        mode["fail"] = None
        jobs.shutdown()


def test_epoch_budgets_obey_the_server_limit(tmp_path):
    """_seconds returned None for '400ep' so `budget='99999999ep'` (and epochs=99999999 for train,
    trials and sweeps) ran without any limit."""
    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        with pytest.raises(ServiceError, match="limit"):
            svc.call("dlnet_design", {"data": "x.csv", "budget": "99999999ep"})
        with pytest.raises(ServiceError, match="limit"):
            svc.call("dlnet_sweep", {"action": "plan", "packages": ["p"], "epochs": 99999999})
        with pytest.raises(ServiceError, match="limit"):
            svc.call(
                "dlnet_sweep", {"action": "plan", "packages": ["p"], "space": "epochs=10,99999999"}
            )
        with pytest.raises(ServiceError, match="limit"):
            svc.call("dlnet_trial_control", {"action": "clone", "trial": "t", "epochs": 99999999})
        with pytest.raises(ServiceError, match="not a number"):
            svc._check_hp_epochs({"epochs": "many"})
        svc._check_budget("400ep")  # a sane epoch budget still passes
        capped = mcp_tools.Service(tmp_path / "ws2", max_budget="50ep")
        try:
            with pytest.raises(ServiceError, match="limit"):
                capped._check_budget("51ep")
        finally:
            capped.close()
    finally:
        svc.close()


def test_mcp_leaderboard_keeps_the_honesty_fields(tmp_path):
    """_board copied only some fields: val_noise, noise_source, group, roles, n_splits and test_std were
    dropped, and a single run showed val_std 0 as if it were exact."""
    from test_mcp_explore import make_run

    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        run = make_run(svc)
        f = run / "leaderboard.json"
        b = json.loads(f.read_text())
        b["top_k"][0].update(noise_source="seeds", n_splits=2)
        b["top_k"][1].update(n_runs=1, val_std=0.0, test_std=0.0, noise_source="floor")
        f.write_text(json.dumps(b))
        top = svc.call("dlnet_leaderboard", {"run": "r1"})["top_k"]
        for k in ("val_noise", "noise_source", "group", "roles", "n_splits", "test_std"):
            assert k in top[0], k
        assert top[0]["val_std"] == 0.01 and "single_run" not in top[0]
        assert top[1]["val_std"] is None and top[1]["test_std"] is None and top[1]["single_run"]
        cmp_ = svc.call("dlnet_compare", {"run": "r1"})
        assert "single run" in cmp_["markdown"] and cmp_["entries"][0]["noise_source"] == "seeds"
        ex = svc.call("dlnet_explain", {"package": "runs/r1/top2_mlp"})
        assert "single run" in ex["statements"][0] and ex["facts"]["noise_source"] == "floor"
    finally:
        svc.close()


def test_an_unreadable_result_is_not_ok(tmp_path):
    """`ok: true` was reported together with `result_error` when the job's result could not be read."""
    import sys

    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        job = svc.jobs.submit(
            "plan", [sys.executable, "-c", "pass"], extra={"plan": "jobs/none.json"}
        )
        assert job.done.wait(30) and job.status == "succeeded"
        d = svc._result(job)
        assert d["ok"] is False and "result_error" in d
    finally:
        svc.close()


def test_same_name_design_runs_are_reserved(tmp_path):
    """Two queued dlnet_design(name='x') both passed run_dir (the folder did not exist yet) and the
    second one silently deleted the first's output. The name is now reserved until the job ends."""
    import sys

    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    svc = mcp_tools.Service(tmp_path / "ws", max_jobs=1, default_wait=5)
    ws = svc.ws
    try:
        out = ws.run_dir("x")
        with pytest.raises(ServiceError, match="reserved"):
            ws.run_dir("x")
        # a submit that fails gives the name back
        with pytest.raises(ServiceError):
            svc.call("dlnet_design", {"name": "y", "data": "missing.csv"})
        ws.run_dir("y")
        ws.release_run(ws.root / "runs" / "y")
        # the owning job ends: the name is free again (nothing was written there)
        slow = svc.jobs.submit(
            "design", [sys.executable, "-c", "import time; time.sleep(30)"], out=out
        )
        queued = svc.jobs.submit("design", [sys.executable, "-c", "pass"], out=ws.run_dir("z"))
        with pytest.raises(ServiceError, match="reserved"):
            ws.run_dir("z")
        svc.jobs.cancel(queued.id)  # a cancelled queued job releases its name
        ws.run_dir("z")
        ws.release_run(ws.root / "runs" / "z")
        svc.jobs.cancel(slow.id)
        assert slow.done.wait(30)
        ws.run_dir("x")
        ws.release_run(out)
        # a lock left by a dead process is taken over; a finished run's folder still blocks the name
        lock = ws.root / "runs" / ".stale.lock"
        lock.write_text("999999999")
        ws.run_dir("stale")
        (ws.root / "runs" / "full").mkdir()
        (ws.root / "runs" / "full" / "f").write_text("1")
        with pytest.raises(ServiceError, match="already exists"):
            ws.run_dir("full")
        bad = ws.root / "runs" / ".junk.lock"
        bad.write_text("not a pid")
        ws.run_dir("junk")
    finally:
        svc.close()


def test_trial_writes_do_not_race_and_the_sweep_driver_reports_a_crash(tmp_path):
    """trial.json was written through ONE fixed `trial.json.tmp` with no lock: two threads refreshing the
    same trial (get, listing, sweep driver, UI, MCP) lost the rename (FileNotFoundError) or interleaved.
    A sweep driver that hit any other exception died silently and the sweep stayed `running` forever."""
    import threading

    from dlnet import service, sweep, trials

    p = tmp_path / "trial.json"
    errs = []

    def hammer(i):
        try:
            for n in range(150):
                trials._write(p, {"who": i, "n": n})
        except Exception as e:  # noqa: BLE001 - pragma: no cover - only on the old code
            errs.append(e)

    ts = [threading.Thread(target=hammer, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and json.loads(p.read_text())["n"] == 149
    assert [f.name for f in tmp_path.iterdir()] == ["trial.json"]  # no temp file left behind
    with pytest.raises(OSError):  # a failed write raises (and leaves no temp file)
        trials._write(tmp_path / "no-such-dir" / "t.json", {})
    ws = service.Workspace(tmp_path / "ws")
    s = sweep.Sweeps(trials.Trials(ws))
    s.poll = 0.05
    sid = "sw-260101-000000-abcd"
    d = s.dir / sid
    d.mkdir(parents=True)
    (d / "sweep.json").write_text(json.dumps({"id": sid, "status": "running", "items": []}))

    def boom(_sid):
        raise ZeroDivisionError("bad")

    s.advance = boom
    s._drive(sid)
    s._drivers[sid].join(10)
    got = json.loads((d / "sweep.json").read_text())
    assert got["status"] == "failed" and "ZeroDivisionError" in got["error"]


def test_sweep_numbers_ranking_and_all_failed(tmp_path):
    """`batch=0.5` became 0, `lr=nan` passed and `inf` raised OverflowError; configurations were ranked by
    the mean of whichever seeds succeeded (one lucky seed beat three) and across different epochs; a sweep
    whose every trial failed ended `done`."""
    from dlnet import service, sweep, trials
    from dlnet.service import ServiceError

    for bad, msg in (("batch=0.5", "whole number"), ("lr=nan", "finite"), ("lr=inf", "finite"),
                     ("epochs=2.5", "whole number")):  # fmt: skip
        with pytest.raises(ServiceError, match=msg):
            sweep.parse_space(bad)
    assert sweep.parse_space("batch=16.0 seed=0,1") == {"batch": [16], "seed": [0, 1]}

    def row(lr, seed, val, epochs=10):
        return {"package": "p", "hparams": {"lr": lr, "seed": seed, "epochs": epochs}, "status": "succeeded",
                "best_val": val, "trial": f"t{lr}{seed}{epochs}"}  # fmt: skip

    rows = [row(0.1, s, v) for s, v in ((0, 0.80), (1, 0.81), (2, 0.82))]
    rows += [row(0.2, 0, 0.99)]  # one lucky seed
    rows += [row(0.3, s, 0.9) for s in (0, 1, 2)] + [
        row(0.3, s, 0.95, epochs=50) for s in (0, 1, 2)
    ]
    ranked, left = sweep.Sweeps.groups(rows)
    assert {g["hparams"]["lr"] for g in ranked} == {0.1, 0.3} and all(g["n"] == 3 for g in ranked)
    assert ranked[0]["hparams"]["lr"] == 0.3 and ranked[0]["hparams"]["epochs"] == 10
    assert {(g["hparams"]["lr"], g["hparams"]["epochs"]) for g in left} == {(0.2, 10), (0.3, 50)}
    assert all("not comparable" in g["reason"] for g in left)
    assert sweep.Sweeps.rank(rows) == ranked and sweep.Sweeps.unranked(rows) == left

    ws = service.Workspace(tmp_path / "ws")
    s = sweep.Sweeps(trials.Trials(ws))
    sid = "sw-260101-000000-abcd"
    d = s.dir / sid
    d.mkdir(parents=True)
    tid = "tr-260101-000000-aaaa"
    td = s.trials.dir / tid
    td.mkdir(parents=True)
    (td / "trial.json").write_text(json.dumps({"id": tid, "status": "failed", "job_id": None}))
    sw = {"id": sid, "status": "running", "items": [{"trial": tid, "error": None, "backend": "local",
                                                     "package": "p", "hparams": {}}], "backends": ["local"],
          "promote_best": False, "data": "d", "colab_gpu": "T4", "local_slots": 1}  # fmt: skip
    (d / "sweep.json").write_text(json.dumps(sw))
    out = s.advance(sid)
    assert out["status"] == "failed" and "none of the 1 trials succeeded" in out["error"]


def _fake_trial(ws, tid, package, best_val, weights=b"w"):
    """A succeeded trial folder with a package that holds weights and one metrics row."""
    from dlnet import trials

    d = ws.root / "trials" / tid
    (d / "package").mkdir(parents=True)
    (d / "package" / "model.pt").write_bytes(weights)
    (d / "package" / "preprocess.json").write_bytes(weights + b"-pre")
    (d / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "val": best_val}) + "\n")
    (d / "trial.json").write_text(json.dumps({"id": tid, "package": package, "status": "succeeded",
                                              "promote": True, "promoted": False}))  # fmt: skip
    return trials


def test_promotion_keeps_the_better_weights_and_swaps_the_pair(tmp_path):
    """A 1-epoch probe replaced a good model (promote defaulted to True with no comparison) and the two
    files were copied one by one. Now: automatic promotion needs a better best_val than the one stored;
    an explicit promote still forces; model.pt and preprocess.json move together."""
    from dlnet import service, trials

    ws = service.Workspace(tmp_path / "ws")
    pkg = ws.root / "runs" / "r" / "top1_a"
    pkg.mkdir(parents=True)
    (pkg / "model.pt").write_bytes(b"old")
    tr = trials.Trials(ws)
    for tid, val, w in (("tr-260101-000000-aaaa", 0.90, b"good"), ("tr-260101-000001-bbbb", 0.50, b"probe"),
                        ("tr-260101-000002-cccc", 0.95, b"better")):  # fmt: skip
        _fake_trial(ws, tid, "runs/r/top1_a", val, w)
    assert tr.promote("tr-260101-000000-aaaa", force=False)["promoted"]
    assert (pkg / "model.pt").read_bytes() == b"good" and (
        pkg / "preprocess.json"
    ).read_bytes() == b"good-pre"
    assert tr.promoted_score("runs/r/top1_a") == 0.90
    out = tr.promote("tr-260101-000001-bbbb", force=False)  # the probe: skipped
    assert out["promoted"] is None and "does not beat" in out["skipped"]
    assert (pkg / "model.pt").read_bytes() == b"good"
    t = tr.get("tr-260101-000001-bbbb")  # automatic path through refresh: no retry, reason recorded
    assert t["promote"] is False and "does not beat" in t["promote_skipped"]
    assert tr.promote("tr-260101-000002-cccc", force=False)["promoted"]
    assert (pkg / "model.pt").read_bytes() == b"better" and tr.promoted_score(
        "runs/r/top1_a"
    ) == 0.95
    assert tr.promote("tr-260101-000001-bbbb")["promoted"]  # explicit: always
    assert (pkg / "model.pt").read_bytes() == b"probe" and not list(pkg.glob(".*"))
    # a failure while swapping puts the first file back
    _fake_trial(ws, "tr-260101-000003-dddd", "runs/r/top1_a", 0.99, b"new")
    real = os.replace
    n = {"i": 0}

    def flaky(a, b):
        n["i"] += 1
        if n["i"] == 2:
            raise OSError("disk")
        real(a, b)

    os.replace = flaky
    try:
        with pytest.raises(OSError):
            tr.promote("tr-260101-000003-dddd")
    finally:
        os.replace = real
    assert (pkg / "model.pt").read_bytes() == b"probe" and not list(pkg.glob(".*"))


def test_resume_does_not_duplicate_epochs_in_metrics(tmp_path, monkeypatch):
    """The checkpoint is written every few epochs but metrics.jsonl every epoch: after a crash a resume
    replayed the epochs after the checkpoint and appended them AGAIN (epochs_done was overcounted)."""
    from dlnet.zoo import families

    d = _tab_data()
    cfg = families.complete(
        {"family": "mlp", "width": 8, "depth": 1, "dropout": 0.0}, "tabular", (4,), 2
    )
    track = tmp_path / "t"
    monkeypatch.setenv("DLNET_TRACK", str(track))
    monkeypatch.setenv("DLNET_CKPT_EVERY", "3")
    core.train_full(
        families.tabular_model(cfg, 4, 2), d, 3e-3, 1e-4, 32, 3
    )  # checkpoint at epoch 3
    with open(
        track / "metrics.jsonl", "a"
    ) as f:  # the crashed run got two epochs further, no checkpoint
        f.write("not json\n")
        f.writelines(json.dumps({"epoch": e, "val": 0.5}) + "\n" for e in (4, 5))
        f.write(json.dumps({"final": True}) + "\n")
    monkeypatch.setenv("DLNET_RESUME", "1")
    core.train_full(families.tabular_model(cfg, 4, 2), d, 3e-3, 1e-4, 32, 6)
    rows = [json.loads(x) for x in (track / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4, 5, 6]
    core.truncate_metrics(tmp_path / "nowhere", 3)  # no metrics file: nothing to do


def test_restart_stops_an_orphaned_job_process_and_delete_run_sees_other_servers(tmp_path):
    """After a restart a job was marked `lost` while its start_new_session child could still run; and
    dlnet_delete_run looked only at this process's own jobs, so a run another server was writing to
    could be deleted under it."""
    import subprocess
    import sys

    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    ws = tmp_path / "ws"
    (ws / "jobs").mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    kw = {"start_new_session": True, "stdin": subprocess.DEVNULL}
    orphan = subprocess.Popen(["sleep", "60"], **kw)
    other = subprocess.Popen(["sleep", "61"], **kw)
    try:
        # Popen returns when the kernel closes its pipe, a moment before /proc/<pid>/cmdline has the new
        # program: on a loaded machine the orphan was read too early and not recognised
        for p in (orphan, other):
            while not Path(f"/proc/{p.pid}/cmdline").read_bytes().startswith(b"sleep"):
                time.sleep(0.01)

        def rec(jid, pid, argv, **extra):
            (ws / "jobs" / f"{jid}.json").write_text(json.dumps({
                "id": jid, "kind": "train", "status": "running", "argv": argv, "owner": dead.pid,
                "pid": pid, **extra}))  # fmt: skip

        rec("job-orphan", orphan.pid, ["sleep", "60"])
        rec("job-reused", other.pid, ["python", "train.py"])  # same pid number, another program
        rec("job-gone", dead.pid, ["sleep", "5"])
        rec("job-nopid", None, [])
        rec("job-other", None, ["x"], owner=other.pid, out="runs/busy", kind="design")
        (ws / "runs" / "busy").mkdir(parents=True)
        svc = mcp_tools.Service(ws, default_wait=5)
        try:
            j = svc.jobs.jobs["job-orphan"]
            assert j.status == "lost" and "has been stopped" in j.error
            assert orphan.wait(10) is not None  # the process really is gone
            assert svc.jobs.jobs["job-reused"].status == "lost"
            assert (
                "has been stopped" not in svc.jobs.jobs["job-reused"].error and other.poll() is None
            )
            assert "has been stopped" not in svc.jobs.jobs["job-gone"].error
            assert "has been stopped" not in svc.jobs.jobs["job-nopid"].error
            with pytest.raises(ServiceError, match="another server"):
                svc.call("dlnet_delete_run", {"run": "busy"})
            assert (ws / "runs" / "busy").exists()
        finally:
            svc.close()
    finally:
        for p in (orphan, other):
            p.kill()
            p.wait()


def test_robustness_edges(tmp_path, monkeypatch):
    """The remaining branches of the robustness fixes: a failed submit gives a paper's run name back, an
    orphan that cannot be signalled, a failed sweep write, a failed promote_best, a stale trial record."""
    import sys
    from pathlib import Path

    from dlnet import mcp_tools, service, sweep, trials
    from dlnet.service import ServiceError

    assert mcp_tools._pm(None, None, 3) == "-"
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        card = svc.ws.root / "data" / "c.json"
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text("{}")

        def refuse(*a, **k):
            raise ServiceError("refused")

        monkeypatch.setattr(svc.jobs, "submit", refuse)
        with pytest.raises(ServiceError, match="refused"):
            svc.call("dlnet_paper", {"action": "build", "cards": ["data/c.json"], "name": "pp"})
        monkeypatch.undo()
        svc.ws.run_dir("pp")  # the name was given back
        svc.ws.release_run(svc.ws.root / "runs" / "pp")
    finally:
        svc.close()
    me = service.Job(kind="t", pid=os.getpid(), argv=[x for x in Path("/proc/self/cmdline").read_bytes().decode().split("\0") if x])  # fmt: skip

    def gone(*_a):
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", gone)
    assert service.Jobs._stop_orphan(me) is False
    monkeypatch.undo()

    ws = service.Workspace(tmp_path / "ws2")
    s = sweep.Sweeps(trials.Trials(ws))
    with pytest.raises(OSError):
        s._save(tmp_path / "missing-dir", {})
    sid, tid = "sw-260101-000000-abcd", "tr-260101-000000-aaaa"
    d = s.dir / sid
    d.mkdir(parents=True)
    td = s.trials.dir / tid
    td.mkdir(parents=True)
    (td / "trial.json").write_text(json.dumps({"id": tid, "status": "succeeded"}))
    (td / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "val": 0.5}) + "\n")
    (td / "result.json").write_text("{}")
    stale = {"id": tid, "status": "running", "job_id": None}
    assert s.trials.refresh(td, stale)["status"] == "succeeded"  # the disk says it ended meanwhile
    item = {"trial": tid, "error": None, "backend": "local", "package": "p", "hparams": {}}
    (d / "sweep.json").write_text(json.dumps({"id": sid, "status": "running", "items": [item],
        "backends": ["local"], "promote_best": True, "data": "d", "colab_gpu": "T4", "local_slots": 1}))  # fmt: skip

    def nope(_sid):
        raise ServiceError("cannot promote")

    s.promote = nope
    out = s.advance(sid)
    assert out["status"] == "done" and out["error"] == "cannot promote"
    assert sys.version


# ================================================================ result integrity (v2.x)
def test_run_cache_key_depends_on_recipe_amp_and_device(monkeypatch):
    """Was: re-running into the same --out with --recipe plain / --amp bf16 returned the scores of
    the old recipe, because the key ignored core.RECIPE / AMP / DEVICE."""
    d, cfg = _tab_data(), _cfg()
    base = search.RunCache.key(cfg, d, 0, 4)
    assert search.RunCache.key(cfg, d, 0, 4) == base
    for name, value in (("RECIPE", "plain"), ("AMP", "bf16"), ("DEVICE", "other-device")):
        monkeypatch.setattr(core, name, value)
        assert search.RunCache.key(cfg, d, 0, 4) != base, name
        monkeypatch.undo()


def test_tolerance_is_relative_for_unbounded_scores():
    """Was: an absolute 0.01 on score = -rmse: target ~1e5 gave a window of ~0 (the biggest model
    won), target ~1e-3 put every model in the window (the smallest won whatever its error)."""
    from dlnet import objectives

    def pick(scale):
        small = {"family": "s", "params": 10}
        big = {"family": "b", "params": 1000}
        # the big model is 20% better than the small one, on any target scale
        entries = [(big, -1.0 * scale), (small, -1.2 * scale)]
        return objectives.order(entries, objective="params", tol=0.01, primary="neg_rmse")[0]

    assert [pick(s) for s in (1e5, 1.0, 1e-3)] == [0, 0, 0]  # 20% worse is outside a 1% window
    # a model 0.5% worse is inside the window at every scale: the smaller one wins
    for s in (1e5, 1e-3):
        entries = [
            ({"family": "b", "params": 1000}, -s),
            ({"family": "s", "params": 10}, -1.005 * s),
        ]
        assert objectives.order(entries, "params", tol=0.01, primary="neg_rmse")[0] == 1
    # accuracy in [0, 1] keeps the absolute meaning
    e = [({"family": "b", "params": 1000}, 0.90), ({"family": "s", "params": 10}, 0.895)]
    assert objectives.order(e, "params", tol=0.01, primary="accuracy")[0] == 1


def _tab_args(path, seed=0):
    import argparse

    return argparse.Namespace(data=str(path), target="y", task="auto", seed=seed)


def _csv(tmp_path, n=200):
    import pandas as pd

    X, y = _tab_xy(n, seed=3)
    df = pd.DataFrame(X, columns=list("abcd"))
    df["y"] = y
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    return p


def _rows(d, k):
    """The ORIGINAL feature rows of a split (undoing each fold's own standardisation)."""
    pp = d["preprocess"]
    raw = d["Xnp"][k] * pp["std"] + pp["mean"]
    return {tuple(np.round(r, 3)) for r in raw}


def test_extra_folds_do_not_put_selection_rows_in_the_test_set(tmp_path):
    """Was: fold i was a re-split with seed + i, so its test rows overlapped fold 0's train and
    validation rows (the rows architecture and epochs were selected on)."""
    p = _csv(tmp_path)
    plugin = plugins.get_plugin("tabular")
    data = plugin.prepare(_tab_args(p, 0))
    other = plugin.prepare(_tab_args(p, 1))  # the old fold 1: the leak this test documents
    assert _rows(other, "te") & (_rows(data, "tr") | _rows(data, "va"))
    folds, optimistic = cli._build_folds(plugin, _tab_args(p, 0), data, 3)
    assert len(folds) == 3 and not optimistic
    selection = _rows(data, "tr") | _rows(data, "va")
    for f in folds:
        assert _rows(f, "te") == _rows(data, "te")  # one shared held-out test set
        assert not _rows(f, "te") & _rows(f, "tr") and not _rows(f, "te") & _rows(f, "va")
    for f in folds[1:]:
        assert not _rows(f, "te") & selection
    assert _rows(folds[1], "tr") != _rows(data, "tr")  # the folds still differ in train / val


def test_fold_zero_split_is_unchanged_by_the_shared_test_set(tmp_path):
    p = _csv(tmp_path)
    plugin = plugins.get_plugin("tabular")
    a = plugin.prepare(_tab_args(p, 0))
    with core.fixed_test(0):
        b = plugin.prepare(_tab_args(p, 0))
    assert np.array_equal(a["Xnp"]["tr"], b["Xnp"]["tr"]) and np.array_equal(
        a["y_raw"]["te"], b["y_raw"]["te"]
    )


def test_plugin_without_shared_test_set_is_marked_optimistic(tmp_path, monkeypatch):
    p = _csv(tmp_path)
    plugin = plugins.get_plugin("tabular")
    data = plugin.prepare(_tab_args(p, 0))
    import contextlib

    monkeypatch.setattr(core, "fixed_test", lambda seed: contextlib.nullcontext())
    _, optimistic = cli._build_folds(plugin, _tab_args(p, 0), data, 2)
    assert optimistic


def test_optimistic_test_numbers_never_declare_a_win():
    top = _top(0.95, 0.005, 0.95)
    refs = [_ref("rf", 0.80, 0.80)]
    assert export.verdict(top, refs, 500, "classification")["beats_reference"] is True
    v = export.verdict(top, refs, 500, "classification", test_optimistic=True)
    assert v["beats_reference"] is False and v["test_optimistic"] is True


def test_failed_seed_runs_are_recorded_not_swallowed():
    """Was: `except: continue`; a candidate whose seeds 1-2 ran out of memory had n_seeds = 1 and
    nothing said so."""
    calls = []

    def flaky(cfg, i, o):
        calls.append(1)
        if len(calls) > 1:
            raise MemoryError("out of memory")
        return build_model(cfg, i, o)

    failed = []
    vals, _, _, _ = search.eval_runs(
        _cfg(), [_tab_data()], flaky, 1, 3, time.time() + 60, failed=failed
    )
    assert len(vals) == 1 and [f["run"] for f in failed] == [1, 2]
    assert "MemoryError" in failed[0]["error"]
    res = {"n_seeds": 1, "epochs": 12, "failed_runs": failed, "cfg": _cfg()}
    assert any(
        "run" in w and "failed" in w
        for w in cli._warnings({}, [res, {**res, "failed_runs": []}], [])
    )
    v = export.verdict(
        _top(0.9, 0.01, 0.9), [_ref("rf", 0.5, 0.5)], 500, "classification", seed_counts=[3, 1]
    )
    assert v["unequal_seeds"] is True and v["seed_counts"] == [3, 1]


def test_equalize_leaves_no_half_trained_trainer_behind():
    d = _tab_data()
    short = search.run_search(
        d, [_cfg()], time.time() + 60, 1, build_model, rungs=(1,), seeds=1, log=lambda *_: None
    )[0]
    long_ = {**short, "epochs": 3, "val_mean": short["val_mean"] - 0.1}
    tr = short["trainer"]
    n0 = tr.epochs_done
    tr.fit = lambda n: (_ for _ in ()).throw(RuntimeError("boom"))
    out = search.equalize([long_, short], [d], build_model, float("inf"), log=lambda *_: None)
    r = next(x for x in out if x is short)
    assert r["epochs"] == 1 and r.get("trainer") is None and tr.epochs_done == n0
    # more_runs must not reuse it as run 0
    search.more_runs(out, [d], build_model, float("inf"), runs=2, log=lambda *_: None)
    assert r["n_seeds"] == 1 or r.get("trainer") is None


def test_all_nan_validation_raises_a_clear_divergence_error(monkeypatch):
    """Was: model.load_state_dict(None) -> TypeError."""
    d = _tab_data()
    monkeypatch.setattr(core.Trainer, "evaluate", lambda self, split: {"score": float("nan")})
    with pytest.raises(FloatingPointError, match="diverged"):
        core.train_full(build_model(_cfg(), 4, 2), d, 1e-2, 1e-4, 32, 2)


def test_cancelled_export_keeps_the_old_output_and_can_be_rerun(tmp_path, monkeypatch):
    """Was: old files deleted first, leaderboard.json written last -> a cancel left a folder that
    check_out_dir refused and dlnet_leaderboard could not read."""
    out = tmp_path / "o"
    _export_minimal(out)
    before = (out / "leaderboard.json").read_text()

    def cancel(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(export.shutil, "copy", cancel)
    with pytest.raises(KeyboardInterrupt):
        _export_minimal(out)
    monkeypatch.undo()
    assert (out / "leaderboard.json").read_text() == before  # old result still readable
    assert export.check_out_dir(out) is True  # a re-run is accepted
    _export_minimal(out)
    assert json.loads((out / "leaderboard.json").read_text())["top_k"]
    assert not [p for p in out.iterdir() if p.name.startswith(".dlnet_")]


def test_cancelled_first_export_can_be_rerun(tmp_path, monkeypatch):
    out = tmp_path / "o"
    monkeypatch.setattr(
        export.shutil, "copy", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt):
        _export_minimal(out)
    monkeypatch.undo()
    export.check_out_dir(out)
    _export_minimal(out)
    assert (out / "leaderboard.json").exists()


def test_equalize_and_more_runs_record_failed_runs():
    d = _tab_data()
    boom = lambda *a: (_ for _ in ()).throw(MemoryError("oom"))
    mk = lambda: search.run_search(
        d, [_cfg()], time.time() + 60, 1, build_model, rungs=(1,), seeds=1, log=lambda *_: None
    )[0]
    # more_runs: the extra runs fail, the single run stays and the failures are kept
    r = mk()
    search.more_runs([r], [d], boom, float("inf"), runs=3, log=lambda *_: None)
    assert r["n_seeds"] == 1 and len(r["failed_runs"]) == 2
    # equalize: trained on, but nothing can be scored afterwards -> no trainer left behind
    short, long_ = mk(), mk()
    long_["epochs"] = 3
    short["trainer"].evaluate = lambda split: {"score": float("nan")}
    out = search.equalize([long_, short], [d], boom, float("inf"), log=lambda *_: None)
    assert next(x for x in out if x is short)["trainer"] is None


@pytest.mark.regression
def test_ssrf_opener_lives_in_netutil_and_mcp_tools_uses_the_same_objects():
    """The SSRF-safe opener moved to dlnet/netutil.py (shared with `dlnet update`): one set of classes."""
    from dlnet import mcp_tools, netutil

    for name in (
        "_PublicHTTPSConnection",
        "_PublicHTTPSHandler",
        "_HttpsOnlyRedirect",
        "_fetch_opener",
    ):
        assert getattr(mcp_tools, name) is getattr(netutil, name)
    assert issubclass(netutil._PublicHTTPSConnection, http.client.HTTPSConnection)
    with pytest.raises(urllib.error.URLError, match="non-https"):
        netutil._HttpsOnlyRedirect().redirect_request(
            urllib.request.Request("https://example.org/a"),
            None,
            302,
            "Found",
            {},
            "http://intranet/x",
        )


@pytest.mark.regression
def test_commands_page_names_where_every_managed_command_lives():
    """`dlnet mcp` had no `cmd.where.mcp` text: the Commands page showed the raw key."""
    from pathlib import Path

    from dlnet import cli_schema

    en = json.loads((Path(__file__).parents[1] / "dlnet/ui/i18n/en.json").read_text("utf-8"))
    for c in cli_schema.commands():
        if "managed" in c:
            assert f"cmd.where.{c['name']}" in en, c["name"]


@pytest.mark.regression
def test_checkbox_sizing_does_not_squash_the_number_field_in_a_check_label():
    """`label.check input` made the "Baselines to export" number box 16 px wide (unreadable)."""
    from pathlib import Path

    css = (Path(__file__).parents[1] / "dlnet/ui/app.css").read_text("utf-8")
    assert "label.check input {" not in css and "label.check input[type=checkbox]" in css


@pytest.mark.regression
def test_promote_grants_every_permission_release_asks_for():
    """Was: `Promote dev to main` died with startup_failure because release.yml's npm job asked for
    `id-token: write` while promote.yml's `release` job (the caller) only granted contents and
    packages; a called workflow cannot exceed its caller. NPM_TOKEN also needs `secrets: inherit`."""
    import pathlib

    import yaml

    wf = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows"
    promote = yaml.safe_load((wf / "promote.yml").read_text(encoding="utf-8"))
    release = yaml.safe_load((wf / "release.yml").read_text(encoding="utf-8"))
    granted = promote["jobs"]["release"].get("permissions", {})
    rank = {"none": 0, "read": 1, "write": 2}
    for name, job in release["jobs"].items():
        for scope, level in (job.get("permissions") or {}).items():
            assert rank[granted.get(scope, "none")] >= rank[level], (
                f"release.yml job {name!r} asks {scope}: {level}, promote.yml grants "
                f"{granted.get(scope, 'none')}"
            )
    assert promote["jobs"]["release"].get("secrets") == "inherit"


@pytest.mark.regression
def test_tests_never_reach_the_real_client_config_dirs():
    """Was: on a CI runner with XDG_CONFIG_HOME set, tests that patched only Path.home wrote the
    runner's real VS Code config and test_register_without_token_creates_a_missing_file failed."""
    import os

    from dlnet import mcp_clients

    assert "XDG_CONFIG_HOME" not in os.environ and "APPDATA" not in os.environ
    assert str(mcp_clients.config_path("vscode")).startswith(str(mcp_clients.Path.home()))


@pytest.mark.regression
def test_refresh_after_the_job_finished_records_why_promotion_did_not_happen(tmp_path):
    """The automatic promotion of a finished job has two quiet outcomes that must be recorded, not
    raised: the stored weights are better ("does not beat") and the package has no weights. The
    older test of the first one used a trial that was already final, so refresh never ran its
    promotion step and the second only ran when real training jobs happened to overlap."""
    from dlnet import service, trials

    ws = service.Workspace(tmp_path / "ws")
    pkg = ws.root / "runs" / "r" / "top1_a"
    pkg.mkdir(parents=True)
    (pkg / "model.pt").write_bytes(b"old")
    tr = trials.Trials(ws)
    _fake_trial(ws, "tr-260101-000000-aaaa", "runs/r/top1_a", 0.90, b"good")
    assert tr.promote("tr-260101-000000-aaaa", force=False)["promoted"]

    def running(tid, val):
        _fake_trial(ws, tid, "runs/r/top1_a", val)
        d = ws.root / "trials" / tid
        rec = json.loads((d / "trial.json").read_text())
        rec.update(status="running", job_id="j-" + tid[-4:], promote=True, promoted=False)
        (d / "trial.json").write_text(json.dumps(rec))
        job = {"status": "succeeded", "started": 1.0, "finished": 2.0, "error": None}
        (ws.root / "jobs" / ("j-" + tid[-4:] + ".json")).write_text(json.dumps(job))
        return d

    (ws.root / "jobs").mkdir(exist_ok=True)
    running("tr-260101-000001-bbbb", 0.50)  # worse than the promoted 0.90
    t = tr.get("tr-260101-000001-bbbb")
    assert t["status"] == "succeeded" and t["promote"] is False
    assert "does not beat" in t["promote_skipped"] and (pkg / "model.pt").read_bytes() == b"good"

    d = running("tr-260101-000002-cccc", 0.99)  # would win, but the run saved no weights
    (d / "package" / "model.pt").unlink()
    t = tr.get("tr-260101-000002-cccc")
    assert (
        t["status"] == "succeeded" and t["promote"] is False and "no weights" in t["promote_error"]
    )


@pytest.mark.regression
def test_the_rpm_build_does_not_run_rpms_post_build_cleanup():
    """Was: the Linux installers jobs of the first release attempt failed after `Wrote: dlnet-2.5.0-1.
    x86_64.rpm` because rpm 6's final `rmbuild` step (chmod -Rf over the build tree of the whole
    PyInstaller bundle) exited non-zero. The build runs in a throw-away container: skip that step."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent / "scripts" / "build_installer.py"
    ).read_text()
    assert "rpmbuild -bb --noclean " in src


@pytest.mark.regression
def test_opt_dlnet_is_not_unknown_when_only_one_package_manager_exists(monkeypatch, tmp_path):
    """x64 CI: rpm -qf gave no answer for /opt/dlnet and uninstall printed 'install kind: unknown'."""
    import sys
    from pathlib import Path

    from dlnet import selfmanage

    exe = tmp_path / "dlnet"
    exe.write_text("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(selfmanage, "run_cmd", lambda cmd, timeout=30: (1, ""))
    monkeypatch.setattr(
        selfmanage.shutil, "which", lambda n: "/usr/bin/rpm" if n == "rpm" else None
    )
    real = Path.resolve
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda s, *a, **k: Path("/opt/dlnet/dlnet") if s == exe else real(s, *a, **k),
    )
    assert selfmanage.detect_install().kind == "rpm"


# --- BUG-001: HTTPS from the installed bundle (qa/reports/2.5.0/bugs/BUG-001.md) ---


class _FakeTLS:
    def __init__(self):
        self.loaded = []

    def load_verify_locations(self, path):
        self.loaded.append(path)


@pytest.mark.regression
def test_tls_context_adds_the_system_ca_bundle_the_frozen_bundle_does_not_know(
    monkeypatch, tmp_path
):
    """`dlnet update` failed CERTIFICATE_VERIFY_FAILED in the rpm: its OpenSSL had no CA store."""
    from dlnet import netutil

    first = tmp_path / "ca-bundle.crt"
    second = tmp_path / "other.crt"
    first.write_text("x")
    second.write_text("x")
    fake = _FakeTLS()
    monkeypatch.setattr(netutil.ssl, "create_default_context", lambda: fake)
    monkeypatch.setattr(netutil, "CA_BUNDLES", (str(tmp_path / "missing"), str(first), str(second)))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    assert netutil.tls_context() is fake
    assert fake.loaded == [str(first)]  # the first bundle that exists, only that one


@pytest.mark.regression
def test_tls_context_prefers_ssl_cert_file_and_survives_an_unreadable_bundle(monkeypatch, tmp_path):
    import ssl

    from dlnet import netutil

    mine = tmp_path / "mine.pem"
    mine.write_text("x")
    fake = _FakeTLS()
    monkeypatch.setattr(netutil.ssl, "create_default_context", lambda: fake)
    monkeypatch.setattr(netutil, "CA_BUNDLES", ())
    monkeypatch.setenv("SSL_CERT_FILE", str(mine))
    netutil.tls_context()
    assert fake.loaded == [str(mine)]

    def broken(path):
        raise ssl.SSLError("bad pem")

    fake.load_verify_locations = broken
    assert netutil.tls_context() is fake  # a bad file never stops the fetch


@pytest.mark.regression
def test_the_public_https_handler_hands_its_context_to_the_connection(monkeypatch):
    import urllib.request

    from dlnet import netutil

    seen = {}
    monkeypatch.setattr(
        urllib.request.AbstractHTTPHandler,
        "do_open",
        lambda self, cls, req, **kw: seen.update(cls=cls, kw=kw) or "reply",
    )
    h = netutil._PublicHTTPSHandler()
    assert h.https_open(object()) == "reply"
    assert seen["cls"] is netutil._PublicHTTPSConnection
    assert seen["kw"]["context"] is h._context


# --- BUG-002: stdio EOF dropped the answer of a call that was about to finish ---


@pytest.mark.regression
def test_stdio_eof_lets_a_call_that_finishes_soon_answer_before_the_server_exits(tmp_path):
    """`printf ... | dlnet mcp --stdio` wrote the file but never printed the tool's reply."""
    import io
    import json
    import sys

    from dlnet import mcp_server, mcp_stdio, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", max_jobs=1, default_wait=30)
    try:
        job = svc.jobs.submit("demo", [sys.executable, "-c", "import time; time.sleep(0.6)"])
        call = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "dlnet_job", "arguments": {"job_id": job.id, "wait": 30}},
        }
        out = io.StringIO()
        mcp_stdio.serve(mcp_server.Protocol(svc), iter([json.dumps(call) + "\n"]), out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        assert [r["id"] for r in replies] == [7] and "error" not in replies[0]
    finally:
        svc.close()


@pytest.mark.regression
def test_stdio_eof_still_cancels_a_call_that_outlasts_the_grace_period(tmp_path, monkeypatch):
    import io
    import json
    import sys
    import time

    from dlnet import mcp_server, mcp_stdio, mcp_tools

    monkeypatch.setattr(mcp_stdio, "EOF_GRACE", 0.2)
    svc = mcp_tools.Service(tmp_path / "ws", max_jobs=1, default_wait=30)
    try:
        job = svc.jobs.submit("demo", [sys.executable, "-c", "import time; time.sleep(60)"])
        call = {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "dlnet_job", "arguments": {"job_id": job.id, "wait": 50}},
        }
        out = io.StringIO()
        t0 = time.time()
        mcp_stdio.serve(mcp_server.Protocol(svc), iter([json.dumps(call) + "\n"]), out)
        assert time.time() - t0 < 15 and out.getvalue() == ""  # cancelled, no reply
        svc.jobs.cancel(job.id)
    finally:
        svc.close()


# ----------------------------------------------------------------------------- duplicates across the split


def _dup_csv(tmp_path, X, y):
    import pandas as pd

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["y"] = y
    df.to_csv(tmp_path / "d.csv", index=False)
    return str(tmp_path / "d.csv")


def _dup_tabular_data(tmp_path, X, y):
    from dlnet import leakage  # noqa: F401  (the check lives there)

    ns = cli.build_parser().parse_args(
        ["design", "--data", _dup_csv(tmp_path, X, y), "--plugin", "tabular", "--target", "y"]
    )
    return plugins.get_plugin("tabular").prepare(ns)


def test_duplicate_samples_across_the_split_are_reported_not_passed_silently(tmp_path):
    """Every row twice: about half of validation/test are copies of training rows. Before the
    fix `prepare` said nothing and the leaderboard reported memorisation as accuracy."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] > 0).astype(int)
    d = _dup_tabular_data(tmp_path, np.concatenate([X, X]), np.concatenate([y, y]))
    assert any("exact duplicates of training" in w for w in d["warnings"])


def test_a_clean_split_has_no_duplicate_warning_and_the_warning_is_not_repeated(tmp_path):
    from dlnet import leakage

    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4))
    d = _dup_tabular_data(tmp_path, X, (X[:, 0] > 0).astype(int))
    assert not any("duplicates" in w for w in d["warnings"])
    assert leakage.duplicate_overlap({}) == (0, 0)  # no inputs, nothing to compare
    toy = {"Xnp": {"tr": np.ones((3, 2)), "va": np.ones((2, 2)), "te": np.zeros((0, 2))}}
    assert leakage.duplicate_overlap(toy) == (2, 2)
    leakage.check(toy)
    leakage.check(toy)
    assert len(toy["warnings"]) == 1  # reported once
    few = {
        "Xtr": np.arange(1000.0)[:, None],
        "Xva": np.arange(1000.0, 1100.0)[:, None],
        "Xte": np.zeros((1, 1)),  # one natural repeat in 101 evaluation rows
    }
    leakage.check(few)
    assert not few.get("warnings")  # one natural repeat in 101 rows is below 1 %: silent


def test_near_duplicates_and_overlapping_windows_across_the_split_are_reported():
    """Copies with float noise, and sliding windows of one recording split at random, leak like
    exact duplicates but exact matching cannot see them (dlnet/leakage.py)."""
    from dlnet import leakage

    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 5))
    noisy = base + rng.normal(scale=1e-5, size=base.shape)  # equal after rounding to 3 decimals
    near = {"Xtr": base.copy(), "Xva": noisy[:30], "Xte": rng.normal(size=(30, 5))}
    assert leakage.duplicate_overlap(near) == (0, 60)  # exact matching sees nothing
    leakage.check(near)
    assert any("near-duplicates" in w for w in near["warnings"])

    sig = rng.normal(size=400)  # one recording, windows of 32 samples every 8 samples
    win = np.stack([sig[i : i + 32] for i in range(0, 368, 8)])[:, None, :]  # (N, 1, T)
    order = rng.permutation(len(win))
    cut = int(0.6 * len(win))
    lapped = {"Xtr": win[order[:cut]], "Xva": win[order[cut:]], "Xte": win[order[cut:]][:0]}
    shared, total = leakage.window_overlap(lapped)
    assert total == len(order) - cut and shared > 0
    leakage.check(lapped)
    assert any("overlapping windows" in w for w in lapped["warnings"])

    apart = {"Xtr": win[:20], "Xva": win[30:], "Xte": win[:0]}  # whole stretches kept apart (gap)
    assert leakage.window_overlap(apart)[0] == 0
    flat = {"Xtr": np.zeros((5, 1, 32)), "Xva": np.zeros((5, 1, 32)), "Xte": np.zeros((5, 1, 32))}
    assert leakage.window_overlap(flat)[0] == 0  # silence is not a shared window
    assert (
        leakage.window_overlap(
            {"Xtr": np.ones((4, 3)), "Xva": np.ones((2, 3)), "Xte": np.ones((2, 3))}
        )[0]
        == 0
    )
    assert leakage.window_overlap({}) == (0, 0)


# ================================================== QA matrix 2.5.0: BUG-003 .. BUG-012
def _tab_csv(path, rows=80, extra=None):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 3))
    lines = ["a,b,c,y"] + [f"{x[0]},{x[1]},{x[2]},{int(x[0] + x[1] > 0)}" for x in X]
    path.write_text("\n".join(lines + (extra or [])) + "\n")
    return path


def test_bug_003_children_do_not_inherit_the_bundle_library_path(monkeypatch):
    """A frozen bundle sets LD_LIBRARY_PATH for itself; chromium, git or an agent CLI started by DLNet
    then loaded the bundle's old libstdc++ and failed to start."""
    import sys

    from dlnet import cli_util

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/dlnet/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    assert cli_util.child_env()["LD_LIBRARY_PATH"] == "/usr/local/lib"
    monkeypatch.delenv("LD_LIBRARY_PATH_ORIG")
    assert "LD_LIBRARY_PATH" not in cli_util.child_env()  # the user had none
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/x")
    assert cli_util.child_env()["LD_LIBRARY_PATH"] == "/usr/lib/x"  # not a bundle: untouched


def test_bug_003_programs_dlnet_starts_use_the_clean_environment(monkeypatch, tmp_path):
    import subprocess
    import sys

    from dlnet import advisor, selfmanage

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/dlnet/_internal")
    monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: seen.append(k.get("env")) or Done())
    selfmanage.run_cmd(["true"])
    selfmanage.run_visible(["true"])
    advisor.run("true", "prompt", 5)
    assert len(seen) == 3
    assert all(e is not None and "LD_LIBRARY_PATH" not in e for e in seen), seen


def test_bug_004_serve_uses_dlnet_workspace_like_the_other_commands(tmp_path, monkeypatch):
    from dlnet import mcp_tools

    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "w"))
    args = cli.build_parser().parse_args(["serve"])
    assert args.workspace is None  # the default is resolved by the service, from the environment
    svc = mcp_tools.Service(args.workspace)
    try:
        assert svc.ws.root == (tmp_path / "w").resolve()
    finally:
        svc.close()
    monkeypatch.delenv("DLNET_WORKSPACE")
    assert mcp_tools.Service(None)._root == "dlnet-workspace"  # the documented default


def test_bug_005_ctrl_c_is_one_line_and_exit_130(monkeypatch, capsys):
    def interrupted(argv=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_main", interrupted)
    assert cli.main(["design", "-d", "x.csv"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err and err.count("\n") == 1


def test_bug_006_an_infinite_cell_is_a_missing_value_not_a_crash(tmp_path):
    csv = _tab_csv(tmp_path / "i.csv", extra=["inf,1,1,0", "1,-inf,1,1"])
    warns: list = []
    X, _y, _cols = core.load_csv(str(csv), "y", warns)
    assert not np.isinf(X).any() and np.isnan(X).sum() == 2
    assert any("infinite" in w for w in warns)


def test_bug_006_design_on_a_csv_with_inf_finishes(tmp_path, capsys):
    csv = _tab_csv(tmp_path / "i.csv", extra=["inf,1,1,0"])
    rc = cli.main(["design", "-d", str(csv), "-t", "y", "--budget", "30ep", "--topk", "1", "--per-family", "1",
                   "--zoo", "1", "--evolve", "0", "-o", str(tmp_path / "o")])  # fmt: skip
    assert rc == 0 and (tmp_path / "o" / "leaderboard.json").exists()


def test_bug_007_a_full_disk_is_one_line_and_leaves_no_temp_folder(tmp_path, monkeypatch):
    import errno

    from dlnet.cli_util import CliError

    csv = _tab_csv(tmp_path / "d.csv")

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(export, "_write_model_files", full)
    with pytest.raises(CliError) as e:
        cli.main(["design", "-d", str(csv), "-t", "y", "--budget", "30ep", "--topk", "1", "--per-family", "1",
                  "--zoo", "1", "--evolve", "0", "-o", str(tmp_path / "o")])  # fmt: skip
    assert e.value.code == 1 and "cannot write" in e.value.message and "No space" in e.value.message
    assert not (tmp_path / "o" / export.TMP_NAME).exists()


@pytest.mark.parametrize("cmd", [["gan"], ["unfold"], ["paper", "check"]])
def test_bug_008_a_missing_file_is_one_line_for_every_command(cmd, tmp_path, capsys):
    from dlnet.cli_util import CliError

    argv = (
        [*cmd, "--data", str(tmp_path / "none.npz")]
        if cmd[0] != "paper"
        else [*cmd, str(tmp_path / "none.yaml")]
    )
    with pytest.raises(CliError) as e:
        cli.main(argv)
    assert e.value.code == 2 and "none." in e.value.message and e.value.error_id == "E-FILE-MISSING"
    assert "Traceback" not in capsys.readouterr().err


def test_bug_009_a_broken_card_is_one_line_with_the_file_and_the_line(tmp_path, capsys):
    bad = tmp_path / "b.yaml"
    bad.write_text("paper: [unclosed\n  - {")
    assert cli.main(["paper", "check", str(bad)]) == 1
    out = capsys.readouterr()
    assert (
        "b.yaml" in out.out + out.err and "line" in out.out + out.err and "Traceback" not in out.err
    )
    js = tmp_path / "b.json"
    js.write_text("{not json")
    assert cli.main(["paper", "check", str(js)]) == 1
    assert "b.json" in capsys.readouterr().out


def test_bug_010_package_commands_run_without_sudo_for_root_or_a_machine_without_it(
    monkeypatch, capsys
):
    import shutil
    import subprocess

    from dlnet import selfmanage

    ran = []
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: ran.append(c) or 0)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    assert selfmanage._run_all([["sudo", "apt", "remove", "dlnet"]])
    assert ran == [["apt", "remove", "-y", "dlnet"]]  # root: no sudo
    ran.clear()
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    selfmanage._run_all([["sudo", "dnf", "remove", "dlnet"]])
    assert ran == [["sudo", "dnf", "remove", "-y", "dlnet"]]  # a normal user keeps sudo

    monkeypatch.undo()
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(shutil, "which", lambda n: None)

    def no_sudo(cmd, **k):
        raise FileNotFoundError(2, "No such file", "sudo")

    monkeypatch.setattr(subprocess, "run", no_sudo)
    assert selfmanage.run_visible(["sudo", "apt", "remove", "dlnet"]) == 127
    err = capsys.readouterr().err
    assert "sudo is not installed" in err and "apt remove dlnet" in err and "Errno" not in err


def test_bug_011a_an_empty_csv_is_refused_before_a_trial_starts(tmp_path):
    from dlnet import service, trials

    root = tmp_path / "w"
    pkg = root / "runs" / "r" / "top1_x"
    pkg.mkdir(parents=True)
    (pkg / "config.yaml").write_text("{}")
    (pkg / "train.py").write_text("print(1)")
    (root / "data").mkdir()
    (root / "data" / "e.csv").write_text("a,b,y\n")
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 1)
    try:
        with pytest.raises(service.ServiceError, match="no rows") as e:
            trials.Trials(wsp, jobs).start("runs/r/top1_x", "data/e.csv", {"target": "y"})
        assert e.value.error_id == "E-DATA-EMPTY"
    finally:
        jobs.shutdown()


def test_bug_011b_serve_and_ui_turn_sigterm_into_a_clean_stop(monkeypatch):
    """SIGTERM used to kill the server without running its cleanup: a design job it had started kept
    running. The handler makes it the same path as Ctrl-C (svc.close() stops the jobs)."""
    import signal

    from dlnet import cli_util

    before = signal.getsignal(signal.SIGTERM)
    with cli_util.sigterm_as_interrupt():
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler is not before
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) is before  # restored


def test_bug_011b_the_serve_loop_runs_under_that_handler(monkeypatch, tmp_path):
    import argparse
    import signal

    from dlnet import mcp_http, mcp_tools

    seen = {}

    class Httpd:
        url = "http://x"

        def serve_forever(self):
            seen["handler"] = signal.getsignal(signal.SIGTERM)

        def server_close(self):
            pass

    monkeypatch.setattr(mcp_http, "make_server", lambda svc, cfg, c=None, k=None: Httpd())
    args = cli.build_parser().parse_args(["serve", "--workspace", str(tmp_path / "w")])
    assert mcp_http.run(args) == 0
    assert callable(seen["handler"]) and seen["handler"] not in (signal.SIG_DFL, signal.SIG_IGN)
    assert isinstance(args, argparse.Namespace) and mcp_tools


def test_bug_012_registering_the_same_entry_again_does_not_rewrite_the_config(
    tmp_path, monkeypatch
):
    from dlnet import mcp_clients

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"])
    cfg = tmp_path / "config.toml"
    for b in tmp_path.glob("*.dlnet-backup"):
        b.unlink()
    before = cfg.stat().st_mtime_ns
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"])  # identical
    assert cfg.stat().st_mtime_ns == before and not list(tmp_path.glob("*.dlnet-backup"))


def test_bug_012_a_rewrite_keeps_the_owner_of_the_file(tmp_path, monkeypatch):
    from dlnet import mcp_clients

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    cfg = tmp_path / "config.toml"
    cfg.write_text("[tui]\n")
    st = cfg.stat()
    owners = []
    monkeypatch.setattr(os, "chown", lambda p, uid, gid: owners.append((uid, gid)), raising=False)
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"])
    assert owners == [(st.st_uid, st.st_gid)]


def test_bug_012_unregistering_an_entry_that_was_never_added_touches_nothing(tmp_path, monkeypatch):
    from dlnet import mcp_clients

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    cfg = tmp_path / "config.toml"
    cfg.write_text("[tui]\n")
    before = cfg.stat().st_mtime_ns
    mcp_clients.disconnect("codex")
    assert cfg.read_text() == "[tui]\n" and cfg.stat().st_mtime_ns == before
    assert not list(tmp_path.glob("*.dlnet-backup"))


# ------------------------------------------------------------------ QA browser tier: BUG-013, BUG-014


def _new_js() -> str:
    from pathlib import Path

    return (Path(cli.__file__).parent / "ui" / "js" / "pages" / "new.js").read_text(
        encoding="utf-8"
    )


def test_bug_013_the_custom_budget_input_is_never_re_parented_while_typing():
    """`put(budgets, ..., custom)` replaced the children on every keystroke: the input node was
    detached and re-attached, so the browser dropped its focus after each character (no JS runtime
    in the test image, so the source is pinned: the redraw may only touch the preset buttons)."""
    import re

    src = _new_js()
    assert not re.search(r"put\(\s*budgets\b[^;]*\bcustom\b", src, flags=re.DOTALL)
    assert "budgets.append(custom)" in src or "budgets.appendChild(custom)" in src  # attached once


def test_bug_014_run_lands_on_the_job_not_on_a_run_page_that_does_not_exist_yet():
    src = _new_js()
    start = src[src.index("async function start()") :]
    assert "#/results/run/" not in start.split("catch (e)")[0]
    assert start.count("#/toolbox/jobs?id=") >= 2  # the CLI path and the tool path


# ------------------------------------------------- UX-003, UX-005: honest verdict (research QA)


def _hsi_scene(tmp_path):
    rng = np.random.default_rng(0)
    gt = np.zeros((32, 32), dtype=np.int64)
    gt[:16, :16], gt[:16, 16:], gt[16:, :16], gt[16:, 16:] = 1, 2, 3, 4
    base = np.cumsum(rng.normal(size=(4, 12)), axis=1)
    cube = (base[gt - 1] + rng.normal(scale=0.8, size=(32, 32, 12))).astype(np.float32)
    np.savez(tmp_path / "cube.npz", cube=cube, gt=gt)
    return tmp_path / "cube.npz"


def _hsi_args(path, *extra):
    return cli.build_parser().parse_args(["design", "--data", str(path), "--plugin", "hsi", *extra])


def test_ux_003_a_patch_model_on_hsi_defaults_to_a_split_without_leakage(tmp_path):
    plugin = plugins.get_plugin("hsi")
    path = _hsi_scene(tmp_path)
    d = plugin.prepare(_hsi_args(path, "--patch", "5", "--pca", "6"))
    assert d["split_mode"] == "disjoint" and not d.get("leaky_split")
    assert plugin.default_cv_splits(_hsi_args(path, "--patch", "5")) == 3  # few places rank noisily
    one = plugin.prepare(_hsi_args(path, "--patch", "1", "--pca", "6"))  # no patch, no overlap
    assert one["split_mode"] == "pixel" and not one.get("leaky_split")


def test_ux_003_a_forced_pixel_split_with_patches_is_marked_leaky(tmp_path):
    d = plugins.get_plugin("hsi").prepare(
        _hsi_args(_hsi_scene(tmp_path), "--split", "pixel", "--patch", "5", "--pca", "6")
    )
    assert d["split_mode"] == "pixel" and d["leaky_split"] is True


def test_ux_003_a_leaky_split_never_declares_a_win_and_says_why():
    top, refs = _top(0.97, 0.005, 0.97), [_ref("rf", 0.80, 0.80)]
    assert export.verdict(top, refs, 500, "classification")["beats_reference"] is True
    v = export.verdict(top, refs, 500, "classification", leaky_split=True)
    assert v["beats_reference"] is False and v["leaky_split"] is True
    md = "\n".join(
        export._leaderboard_md("classification", {"primary": "accuracy"}, [_row()], [], v, {})
    )
    assert (
        "not reliable" in md.lower()
        and "leaky split" in md
        and "beats the best reference" not in md
    )


def _row():
    return {
        "rank": 1, "name": "m", "roles": [], "group": 0, "epochs": 1, "n_runs": 1, "params": 1,
        "flops": None, "vram_mb": None, "val_mean": 0.9, "val_noise": 0.01, "test_std": 0.0,
        "hyperparameters": {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 8},
        "test": {"score": 0.9, "accuracy": 0.9, "balanced_accuracy": 0.9}, "n_splits": 1,
    }  # fmt: skip


def test_ux_005_one_run_never_claims_a_clear_win_only_an_indication():
    top, refs = _top(0.97, 0.0, 0.97), [_ref("rf", 0.80, 0.80)]
    v = export.verdict(top, refs, 500, "classification", seed_counts=[1, 1])
    assert (
        v["beats_reference"] is False and v["single_seed"] is True and v["indicative_win"] is True
    )
    many = export.verdict(top, refs, 500, "classification", seed_counts=[3, 1])
    assert many["beats_reference"] is True and many["single_seed"] is False  # top-1 has 3 runs
    losing = export.verdict(_top(0.80, 0.0, 0.8), refs, 500, "classification", seed_counts=[1])
    assert losing["indicative_win"] is False
    md = "\n".join(
        export._leaderboard_md("classification", {"primary": "accuracy"}, [_row()], [], v, {})
    )
    assert "indicative, single seed" in md.lower() and "beats the best reference" not in md


def test_ux_005_the_exported_report_and_start_carry_the_same_caveat(tmp_path):
    path = _hsi_scene(tmp_path)
    out = tmp_path / "run"
    rc = cli.main(["design", "--data", str(path), "--plugin", "hsi", "--split", "pixel",
                   "--patch", "5", "--pca", "6", "--budget", "20", "--topk", "1",
                   "--out", str(out)])  # fmt: skip
    assert rc == 0
    report = next(out.glob("*/report.md")).read_text()
    board = __import__("json").loads((out / "leaderboard.json").read_text())
    assert "leaky split" in report  # always
    # the single-seed caveat follows the number of runs the budget allowed (timing dependent)
    assert ("single seed" in report) == (board["top_k"][0]["n_runs"] < 2)
    assert board["verdict"]["leaky_split"] is True and board["verdict"]["beats_reference"] is False


def test_codex_stdio_entry_is_read_without_a_toml_parser(tmp_path, monkeypatch):
    """CI on Python 3.10 (no tomllib) read a stdio entry as {url, auth} only: the fallback that
    reads the table's lines dropped `command` and `args`. Forced here on every Python."""
    from dlnet import mcp_clients

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_clients, "tomllib", None)
    assert mcp_clients.entry("codex") is None  # no config yet: nothing to read
    (tmp_path / "config.toml").write_text('model = "x"\n')
    assert mcp_clients.entry("codex") is None  # a config without the DLNet table
    (tmp_path / "config.toml").unlink()
    r = mcp_clients.connect_stdio("codex", "/bin/dlnet", ["mcp", "--stdio", "--workspace", "/w"])
    assert r["entry"] == {"url": None, "auth": None, "command": "/bin/dlnet",
                          "args": ["mcp", "--stdio", "--workspace", "/w"]}  # fmt: skip
    mcp_clients.connect(
        "codex", "http://127.0.0.1:8765/mcp", "tok"
    )  # a remote entry keeps its shape
    assert mcp_clients.entry("codex") == {
        "url": "http://127.0.0.1:8765/mcp", "auth": "Bearer tok",
    }  # fmt: skip


def test_sigterm_handler_is_left_alone_outside_the_main_thread(monkeypatch):
    """`dlnet ui` / `serve` may run in a worker thread (tests, embedding): only the main thread can
    install a signal handler, elsewhere the context manager does nothing."""
    import signal
    import threading

    from dlnet import cli_util

    before = signal.getsignal(signal.SIGTERM)
    seen = []

    def work():
        with cli_util.sigterm_as_interrupt():
            seen.append(signal.getsignal(signal.SIGTERM))

    th = threading.Thread(target=work)
    th.start()
    th.join()
    assert seen == [before] and signal.getsignal(signal.SIGTERM) is before


def test_csv_row_check_only_looks_at_csv_files(tmp_path):
    from dlnet import trials

    npz = tmp_path / "x.npz"
    npz.write_bytes(b"not read")
    assert trials._csv_has_no_rows(npz) is False
    one = tmp_path / "h.csv"
    one.write_text("a,b\n\n")
    assert trials._csv_has_no_rows(one) is True
    one.write_text("a,b\n1,2\n")
    assert trials._csv_has_no_rows(one) is False


@pytest.mark.regression
def test_npm_launcher_is_the_scoped_package_everywhere():
    """The npm launcher is `@winxkin/dlnet` (the unscoped `dlnet-mcp` was never published): the
    package, its workflow, the registry lookup, the UI command and the docs all name the new one,
    and `npx -y @winxkin/dlnet` can run because the package has exactly one bin."""
    from pathlib import Path

    from dlnet import selfmanage

    root = Path(__file__).resolve().parent.parent
    pkg = json.loads((root / "packaging/npm/package.json").read_text())
    assert pkg["name"] == "@winxkin/dlnet" and len(pkg["bin"]) == 1
    assert pkg["publishConfig"]["access"] == "public"
    assert selfmanage.NPM_LATEST.endswith("/@winxkin%2Fdlnet/latest")
    wf = (root / ".github/workflows/npm.yml").read_text()
    assert "winxkin-dlnet-${V}.tgz" in wf and "dlnet-mcp-${V}.tgz" not in wf
    assert "--access public" in wf and "--provenance" in wf
    for rel in ("README.md", "doc/install.md", "doc/mcp-server.md", "packaging/npm/README.md"):
        text = (root / rel).read_text()
        assert "npx -y @winxkin/dlnet" in text and "npx -y dlnet-mcp" not in text, rel
    assert "@winxkin/dlnet" in (root / "dlnet/ui/js/pages/connect.js").read_text()


@pytest.mark.regression
def test_uninstall_of_an_npm_install_removes_both_package_names():
    from dlnet import selfmanage

    inst = selfmanage._make("npm", "/p", "t")
    names = [c[-1] for c in inst.remove_cmd]
    assert names == ["@winxkin/dlnet", "dlnet-mcp"]


@pytest.mark.regression
def test_release_jobs_run_when_the_ci_gate_is_skipped_by_promote():
    """promote passes ci_done=true, so `gate` is skipped; a bare success() then skips release,
    image and npm (no tag). Each must say !cancelled() and name the result of its direct needs."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parent.parent
    jobs = yaml.safe_load((root / ".github/workflows/release.yml").read_text())["jobs"]
    want = {
        "release": ["needs.installers.result == 'success'"],
        "image": ["needs.release.result == 'success'"],
        "npm": ["needs.release.result == 'success'", "needs.image.result == 'success'"],
    }
    for name, results in want.items():
        cond = str(jobs[name]["if"])
        assert "!cancelled()" in cond, name
        assert "needs.plan.outputs.released == 'false'" in cond, name
        for r in results:
            assert r in cond, (name, r)


def _tiny_design(data, out, *extra):
    argv = ["design", "--data", str(data), "--budget", "20ep", "--topk", "2", "--per-family", "1",
            "--zoo", "2", "--evolve", "0", "--no-proxies", "--threads", "1", "--out", str(out),
            *extra]  # fmt: skip
    assert cli.main(argv) == 0
    return json.loads((out / "leaderboard.json").read_text())


@pytest.mark.regression
def test_a_model_ranked_on_a_short_search_says_it_was_not_trained_to_full_budget(
    tabular_csv, tmp_path
):
    """The Top-1 was ranked at a few epochs (budget arithmetic); the files must say so."""
    out = tmp_path / "o"
    board = _tiny_design(tabular_csv, out, "--target", "y")
    full = board["top_k"][0]["hyperparameters"]["epochs"]
    for row in board["top_k"]:
        assert row["epochs"] < full and row["trained_to_full_budget"] is False
    n = board["top_k"][0]["epochs"]
    phrase = f"ranked at {n} epochs, not trained to full budget"
    md = (out / "leaderboard.md").read_text()
    assert phrase in md.split("## Verdict")[0] and phrase in md.split("## Verdict")[1]
    reports = sorted(out.glob("top1_*/report.md"))
    assert phrase in reports[0].read_text()
    # the statistics of the verdict are untouched by the note
    assert set(board["verdict"]) >= {"beats_reference", "val_margin", "val_noise"}


@pytest.mark.regression
def test_the_full_budget_note_is_absent_when_the_recipe_length_was_reached():
    assert export.full_budget_note(100, 100) is None
    assert "ranked at 12 epochs, not trained to full budget" in export.full_budget_note(12, 100)


@pytest.mark.regression
def test_a_block_split_warns_that_validation_may_not_transfer_to_test(hsi_npz, tmp_path):
    """Based on the split kind only: validation and test are different spatial regions."""
    block = _tiny_design(
        hsi_npz, tmp_path / "b", "--split", "block", "--block-size", "3", "--patch", "1"
    )
    assert any("block split" in w and "may not transfer" in w for w in block["warnings"])
    pixel = _tiny_design(hsi_npz, tmp_path / "p", "--split", "pixel", "--patch", "1")
    assert not any("block split" in w for w in pixel["warnings"])


@pytest.mark.regression
def test_final_share_retrains_the_finalists_longer_without_changing_the_selection(
    tabular_csv, tmp_path
):
    """--final-share reserves part of the budget to retrain the Top-K with the full recipe.
    The ranking and the verdict come from the search; the retrain only adds numbers."""
    base = _tiny_design(tabular_csv, tmp_path / "a", "--target", "y")
    assert all("final_train" not in r for r in base["top_k"])  # off by default
    out = tmp_path / "b"
    board = _tiny_design(tabular_csv, out, "--target", "y", "--final-share", "0.4")
    for row in board["top_k"]:
        f = row["final_train"]
        assert f["epochs"] > row["epochs"] and 0.0 <= f["val"] <= 1.0 and f["test"]
    spent = board["budget"]["epochs_trained"]
    assert spent <= 20 * 1.15  # the retrain draws on the same budget, it does not extend it
    assert any(s["stage"] == "final_retrain" for s in board["budget"]["stages"])
    md = (out / "leaderboard.md").read_text()
    assert "retrained" in md and "Final training" in md
    # the verdict only has the search statistics
    assert "final_train" not in json.dumps(board["verdict"])


@pytest.mark.regression
def test_final_retrain_never_reorders_or_edits_the_search_numbers(
    tabular_csv, tmp_path, monkeypatch
):
    from dlnet import design_run

    seen = {}

    def fake_train_full(model, data, lr, wd, batch, epochs, **kw):
        seen["data"] = data

        class T:
            def evaluate(self, split):
                return {"score": 0.5, "acc": 0.5}

        return T(), None

    monkeypatch.setattr(core, "train_full", fake_train_full)
    chosen = [
        {"cfg": {"lr": 0.01, "wd": 0.0, "batch": 16, "family": "a"}, "epochs": 4, "val_mean": 0.9,
         "n_seeds": 1, "train_seconds": 1.0},
        {"cfg": {"lr": 0.01, "wd": 0.0, "batch": 16, "family": "b"}, "epochs": 4, "val_mean": 0.8,
         "n_seeds": 1, "train_seconds": 1.0},
    ]  # fmt: skip
    before = json.dumps(chosen)
    run = type("R", (), {})()
    run.plugin = type("P", (), {"build_model": staticmethod(lambda c, i, o: object())})()
    run.data = {"in_dim": 3, "out_dim": 2, "primary": "accuracy"}
    run.clock_mode = "work"
    design_run._final_retrain(run, chosen, per_model_epochs=10, recipe=100)
    assert [c["cfg"]["family"] for c in chosen] == ["a", "b"]
    for c in chosen:
        assert c["final_train"]["epochs"] == 10 and c["final_train"]["test"] == {
            "score": 0.5,
            "acc": 0.5,
        }
        c.pop("final_train")
    assert json.dumps(chosen) == before  # nothing else was touched
    # no more epochs than the search already used: nothing to do
    design_run._final_retrain(run, chosen, per_model_epochs=4, recipe=100)
    assert all("final_train" not in c for c in chosen)


@pytest.mark.regression
def test_final_share_is_validated_and_a_failed_retrain_keeps_the_search_result(
    tabular_csv, tmp_path, monkeypatch, capsys
):
    from dlnet import design_run
    from dlnet.cli_util import CliError

    with pytest.raises(CliError, match="--final-share"):
        cli.main(["design", "--data", str(tabular_csv), "--target", "y", "--final-share", "0.9",
                  "--out", str(tmp_path / "x")])  # fmt: skip

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(core, "train_full", boom)
    r = {"cfg": {"lr": 0.1, "wd": 0.0, "batch": 8, "family": "a"}, "epochs": 4}
    run = type("R", (), {})()
    run.plugin = type("P", (), {"build_model": staticmethod(lambda c, i, o: object())})()
    run.data = {"in_dim": 3, "out_dim": 2}
    design_run._final_retrain(run, [r], 10, 100)
    assert "final_train" not in r and "retrain failed" in capsys.readouterr().err


@pytest.mark.regression
def test_per_model_epochs_in_work_and_time_mode():
    from dlnet import design_run

    run = type("R", (), {})()
    run.args = type("A", (), {"final_share": 0.25})()
    run.budget, run.clock_mode = 80.0, "work"
    chosen = [{"epochs": 4, "n_seeds": 2, "train_seconds": 4.0}] * 2
    assert design_run._per_model_epochs(run, chosen) == 10  # 20 reserved epochs / 2 models
    run.budget, run.clock_mode = 80.0, "time"  # 20 s / 2 = 10 s at 0.5 s per epoch
    assert design_run._per_model_epochs(run, chosen) == 20


@pytest.mark.regression
def test_torchscript_export_says_so_when_torch_has_no_torchscript(tmp_path, monkeypatch):
    """torch 2.16 removed TorchScript: `.ts` export died with an AttributeError instead of a message."""
    import torch

    from dlnet import inference

    monkeypatch.delattr(torch.jit, "trace", raising=False)
    with pytest.raises(SystemExit, match=r"TorchScript.*\.pt2"):
        inference.export(torch.nn.Linear(2, 2).eval(), torch.zeros(1, 2), tmp_path / "m.ts")


@pytest.mark.regression
def test_podman_builds_clear_stale_registry_credentials_and_have_a_mirror():
    """2.8.0: `podman build` died pulling python:3.12-slim with "unable to retrieve auth token:
    unauthorized" on the runner (stale docker.io credentials), in image.yml and in the CI job
    `container`. Both must run the shared action before they build."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parent.parent
    action = yaml.safe_load((root / ".github/actions/podman-registry/action.yml").read_text())
    run = action["runs"]["steps"][0]["run"]
    assert "podman logout --all" in run and ".docker/config.json" in run and "auth.json" in run
    assert "mirror.gcr.io" in run and "registries.conf.d" in run
    wf = ".github/workflows/"
    steps = yaml.safe_load((root / wf / "ci.yml").read_text())["jobs"]["container"]["steps"]
    uses = [i for i, s in enumerate(steps) if s.get("uses") == "./.github/actions/podman-registry"]
    build = [i for i, s in enumerate(steps) if "test_container" in str(s.get("run", ""))]
    assert uses and build and uses[0] < build[0]
    # image.yml checks out an older tag when dispatched by hand: it carries the same steps inline
    steps = yaml.safe_load((root / wf / "image.yml").read_text())["jobs"]["image"]["steps"]
    prep = [
        i
        for i, s in enumerate(steps)
        if s.get("run") == run.replace("        ", "").strip()
        or "podman logout --all" in str(s.get("run", ""))
    ]
    build = [i for i, s in enumerate(steps) if "podman build" in str(s.get("run", ""))]
    assert prep and build and prep[0] < build[0]
    assert "mirror.gcr.io" in steps[prep[0]]["run"] and "auth.json" in steps[prep[0]]["run"]


def test_ci_local_podman_shares_the_git_common_dir_label_between_parallel_gates(
    tmp_path, monkeypatch
):
    """Two worktrees running `ci_local.py --podman` at once both mount the shared git directory. With
    `:Z` each container relabelled it with its own private SELinux label, so the other one lost access
    mid-run ("PermissionError: [Errno 13] Permission denied: '/src'", unit and e2e steps killed). The
    shared directory now uses `:z` (shared label); the worktree itself stays private with `:Z`."""
    import importlib.util
    import subprocess as sp
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "ci_local_mounts", Path(__file__).resolve().parent.parent / "scripts" / "ci_local.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    common = tmp_path / "repo" / ".git"
    (common / "worktrees" / "wt").mkdir(parents=True)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {common / 'worktrees' / 'wt'}\n")
    monkeypatch.setattr(mod, "ROOT", wt)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.in_podman(["--podman", "--quick"]) == 0
    run_cmd = calls[-1]
    assert f"{wt}:/src:Z" in run_cmd
    assert f"{common}:{common}:z" in run_cmd and f"{common}:{common}:Z" not in run_cmd


@pytest.mark.parametrize(
    ("kind", "plat"),
    [("pkg", ("macos", "arm64")), ("portable", ("linux", "x64")), ("deb", ("linux", "arm64")),
     ("windows-setup", ("windows", "arm64"))],
)  # fmt: skip
def test_update_without_a_release_asset_for_this_install_says_so(monkeypatch, kind, plat):
    """v2.9.0 ships the Windows x64 setup, the Linux x64 .rpm/.deb and npm only: an old macOS,
    portable or arm64 install gets a clear refusal, not a missing-asset error."""
    from dlnet import selfmanage

    inst = selfmanage._make(kind, "/opt/dlnet", "test")
    info = {"install": inst.to_dict(), "current": "2.8.1", "latest": "9.9.9",
            "status": "newer", "release": {"assets": {}}}  # fmt: skip
    monkeypatch.setattr(selfmanage, "check", lambda via=None: info)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "platform_tag", lambda: plat)
    with pytest.raises(selfmanage.SelfManageError, match="no release asset for this .*npm"):
        selfmanage.update(yes=True)


@pytest.mark.regression
def test_ui_static_files_fetched_by_release_smoke_tests_exist():
    """v2.9.0 release blocked: scripts/build_installer.py smoke-tested js/pages/start.js, which the
    new dashboard shell removed (home.js replaced it). Every static file a smoke script fetches
    must exist under dlnet/ui, so a UI rename cannot break the installers again."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    checked = 0
    for script in ("scripts/build_installer.py", "scripts/test_container.py"):
        tree = ast.parse((root / script).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):
                names = [e.value for e in node.iter.elts if isinstance(e, ast.Constant)]
                if "js/main.js" in names:
                    for name in names:
                        assert (root / "dlnet" / "ui" / name).is_file(), f"{script}: {name}"
                        checked += 1
    assert checked >= 8


def test_budget_section_records_the_thread_count():
    """2.9.0 (RES2-*): the leaderboard's Budget section did not name the thread count."""
    bu = {"budget": "60ep", "mode": "work", "threads": 3, "wall_seconds": 1.0,
          "epochs_trained": 5.0, "overrun_pct": -1.0, "stages": []}  # fmt: skip
    md = "\n".join(export._extras_md({"budget": bu}))
    assert "Threads: 3" in md and "--threads" in md
    assert "Threads" not in "\n".join(export._extras_md({"budget": {**bu, "threads": 0}}))


@pytest.mark.regression
def test_tls_context_falls_back_to_the_bundled_certifi_when_the_system_has_no_ca_store(
    monkeypatch, tmp_path
):
    """2.9.0 LC-deb-update: a minimal Ubuntu has no ca-certificates; `dlnet update` failed
    CERTIFICATE_VERIFY_FAILED. Lookup order: SSL_CERT_FILE, system paths, then certifi."""
    import sys
    import types

    from dlnet import netutil

    bundled = tmp_path / "cacert.pem"
    bundled.write_text("x")
    system = tmp_path / "system.crt"
    system.write_text("x")
    monkeypatch.setitem(sys.modules, "certifi", types.SimpleNamespace(where=lambda: str(bundled)))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    fake = _FakeTLS()
    monkeypatch.setattr(netutil.ssl, "create_default_context", lambda: fake)
    monkeypatch.setattr(netutil, "CA_BUNDLES", (str(tmp_path / "missing"),))
    netutil.tls_context()
    assert fake.loaded == [str(bundled)]  # nothing on the system: certifi
    fake.loaded.clear()
    monkeypatch.setattr(netutil, "CA_BUNDLES", (str(system),))
    netutil.tls_context()
    assert fake.loaded == [str(system)]  # a system bundle wins over certifi
    monkeypatch.setitem(sys.modules, "certifi", None)  # import fails
    assert netutil.certifi_bundle() is None


def test_deb_and_frozen_bundle_carry_a_ca_store():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    assert "ca-certificates" in (root / "packaging" / "linux" / "control").read_text()
    assert 'collect_data_files("certifi")' in (root / "packaging" / "dlnet.spec").read_text()


# ============================================ 2.9.0 DD-hsi / PW-017..021: one class in train
def _qa_hsi_scene(tmp_path):
    """The QA matrix scene: 24 x 24, four 12 x 12 quadrants (classes 1..4), 10 bands."""
    rng = np.random.default_rng(0)
    gt = np.zeros((24, 24), dtype=np.int64)
    gt[:12, :12], gt[:12, 12:], gt[12:, :12], gt[12:, 12:] = 1, 2, 3, 4
    cube = rng.normal(size=(24, 24, 10)).astype(np.float32)
    np.savez(tmp_path / "qa.npz", cube=cube, gt=gt)
    return cube, gt, tmp_path / "qa.npz"


def test_hsi_block_split_that_leaves_one_class_in_train_is_refused_with_the_classes(tmp_path):
    """Was: a block split with patch 9 left class 0 alone in train; the reference SVM crashed."""
    cube, gt, _ = _qa_hsi_scene(tmp_path)
    with pytest.raises(ValueError, match=r"only 1 class.*missing.*--block-size.*--patch.*--frac"):
        hsi_data.build(cube, gt, split="block", seed=0, patch=9, pca=8, block=16)


def test_hsi_prepare_turns_a_refused_split_into_a_data_error_not_a_traceback(tmp_path):
    _, _, path = _qa_hsi_scene(tmp_path)
    with pytest.raises(SystemExit) as e:
        plugins.get_plugin("hsi").prepare(
            _hsi_args(path, "--split", "block", "--patch", "9", "--pca", "8")
        )
    assert e.value.error_id == "E-DATA-UNUSABLE" and "--block-size" in str(e.value)


def test_hsi_plan_and_design_on_the_qa_scene_end_in_a_message_not_a_traceback(tmp_path, capsys):
    _, _, path = _qa_hsi_scene(tmp_path)
    for cmd in ("plan", "design"):
        argv = [cmd, "--data", str(path), "--plugin", "hsi", "--budget", "20s", "--split", "block",
                "--out", str(tmp_path / cmd), "--threads", "1"]  # fmt: skip
        try:
            code = cli.main(argv)
        except SystemExit as e:
            code = e.code
        err = capsys.readouterr().err
        assert code not in (0, None) and "Traceback" not in err and "--block-size" in err


def test_hsi_reference_skips_a_model_that_cannot_be_fitted_and_says_why(
    tmp_path, capsys, monkeypatch
):
    cube, gt, _ = _qa_hsi_scene(tmp_path)
    d = hsi_data.build(cube, gt, split="pixel", seed=0, patch=5, pca=8)
    plugin = plugins.get_plugin("hsi")
    assert len(plugin.reference(d)) == 4  # healthy data: four baselines
    d["y_raw"]["tr"] = np.zeros_like(d["y_raw"]["tr"])  # a train split with one class
    names = [r["name"] for r in plugin.reference(d)]  # the SVMs cannot be fitted: skipped
    assert names and not any(n.startswith("svm") for n in names)
    err = capsys.readouterr().err
    assert "svm_rbf_spectral skipped" in err and "Traceback" not in err

    from sklearn.ensemble import RandomForestClassifier

    def refuse(self, X, y):
        raise ValueError("cannot fit")

    monkeypatch.setattr(RandomForestClassifier, "fit", refuse)
    with pytest.raises(SystemExit) as e:  # nothing could be fitted: a clear data error
        plugin.reference(d)
    assert e.value.error_id == "E-DATA-UNUSABLE" and "no reference baseline" in str(e.value)


def test_hsi_block_split_shrinks_the_block_so_every_class_reaches_train(tmp_path):
    """Four 16 x 16 quadrants and block 16: one train block = one class. Smaller blocks keep all."""
    rng = np.random.default_rng(0)
    gt = np.zeros((32, 32), dtype=np.int64)
    gt[:16, :16], gt[:16, 16:], gt[16:, :16], gt[16:, 16:] = 1, 2, 3, 4
    cube = rng.normal(size=(32, 32, 8)).astype(np.float32)
    d = hsi_data.build(cube, gt, split="block", seed=0, patch=5, pca=6, block=16)
    assert d["info"]["classes_missing_train"] == [] and d["info"]["block"] < 16
    assert min(len(d["y" + k]) for k in ("tr", "va", "te")) > 0
    # no leakage: the block size recorded rebuilds the identical split (config.yaml)
    d2 = hsi_data.build(cube, gt, split="block", seed=0, patch=5, pca=6, block=d["info"]["block"])
    assert np.array_equal(d["y_raw"]["tr"], d2["y_raw"]["tr"])


# ============================== 2.9.0 BUG-016: a rejected POST/PUT must not poison keep-alive
def _keepalive_after_reject(port, first, second, headers_first):
    """Send `first` (method, path, body) and then `second` (method, path, headers) on ONE socket."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    method, path, body = first
    c.request(method, path, body, {"Host": f"127.0.0.1:{port}", **headers_first})
    r1 = c.getresponse()
    r1.read()
    sock_before = c.sock
    m2, p2, h2 = second
    c.request(m2, p2, headers={"Host": f"127.0.0.1:{port}", **h2})
    r2 = c.getresponse()
    r2.read()
    c.close()
    return r1.status, r2.status, sock_before


def test_ui_rejected_posts_and_puts_do_not_corrupt_the_next_request_on_the_connection(
    tmp_path, monkeypatch
):
    import threading

    from dlnet import ui_server

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port, tok = srv.server_address[1], {"X-DLNet-Token": srv.app.token}
    body = b'{"depth":4,"limit":1000}'
    cases = [
        (("POST", "/api/files", body), {"X-DLNet-Token": "stale"}, 401),  # restarted server
        (("POST", "/api/files", body), {"Origin": "http://evil.example", **tok}, 403),
        (("POST", "/api/files", body), {"Host": "evil.example:1", **tok}, 403),
        (("PUT", "/files/other/x.bin", b"x" * 5000), tok, 400),
        (("POST", "/api/files", b"not json"), tok, 400),
    ]
    try:
        for first, hdr, want in cases:
            s1, s2, _ = _keepalive_after_reject(port, first, ("GET", "/api/state", tok), hdr)
            assert (s1, s2) == (want, 200), (first[:2], hdr, s1, s2)
        # a body over the size limit is not read: the answer says the connection closes
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("POST", "/api/files", b"{", {"Host": f"127.0.0.1:{port}",
                  "Content-Length": "2100000", **tok})  # fmt: skip
        r = c.getresponse()
        r.read()
        assert r.status == 400 and r.getheader("Connection") == "close"
        c.close()
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()


def test_mcp_http_rejected_posts_and_puts_do_not_corrupt_the_next_request(tmp_path):
    httpd, svc = _http_server(tmp_path, token="right-token")
    port = httpd.server_address[1]
    good = {"Authorization": "Bearer right-token", "Content-Type": "application/json"}
    body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    cases = [
        (("POST", "/mcp", body), {**good, "Authorization": "Bearer stale"}, 401),
        (("POST", "/mcp", body), {**good, "Origin": "https://evil.example"}, 403),
        (("POST", "/mcp", body), {**good, "Content-Type": "text/plain"}, 415),
        (("POST", "/elsewhere", body), good, 404),
        (("PUT", "/nowhere", b"x" * 3000), good, 404),
        (("PUT", "/files/data/x.bin", b"x" * 3000), {"Authorization": "Bearer stale"}, 401),
    ]
    try:
        for first, hdr, want in cases:
            s1, s2, _ = _keepalive_after_reject(port, first, ("GET", "/healthz", {}), hdr)
            assert (s1, s2) == (want, 200), (first[:2], hdr, s1, s2)
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_settle_unread_body_drains_small_bodies_and_closes_for_the_rest():
    import io
    import types

    from dlnet import netutil

    def handler(headers, body=b""):
        return types.SimpleNamespace(
            headers=headers, rfile=io.BytesIO(body), close_connection=False
        )

    h = handler({"Content-Length": "5"}, b"hello" + b"NEXT")
    assert netutil.settle_unread_body(h) is False and h.rfile.read() == b"NEXT"
    assert netutil.settle_unread_body(handler({})) is False  # no body at all
    for hdr in ({"Content-Length": str(netutil.DRAIN_LIMIT + 1)}, {"Content-Length": "x"},
                {"Transfer-Encoding": "chunked"}):  # fmt: skip
        h = handler(hdr)
        assert netutil.settle_unread_body(h) is True and h.close_connection


# ------------------------------------------------- fix-292: verdict wording and actionable warnings (QA 2.9.1)

_ACTION = re.compile(
    r"raise|lower|use|set|check|pass|increase|reduce|add|run again|if it is|try|with care",
    re.IGNORECASE,
)


@pytest.mark.regression
@pytest.mark.parametrize("flag", ["test_optimistic", "leaky_split"])
def test_fix292_a_no_win_verdict_still_shows_how_close_it_was(flag):
    """Inconclusive / not reliable keep "no win declared" but name the best reference and the noise."""
    top, refs = _top(0.97, 0.005, 0.97), [_ref("rf", 0.80, 0.80)]
    v = export.verdict(top, refs, 500, "classification", **{flag: True})
    assert v["beats_reference"] is False
    md = "\n".join(
        export._leaderboard_md("classification", {"primary": "accuracy"}, [_row()], [], v, {})
    )
    section = md.split("## Verdict")[-1].split("\n## ")[0]
    assert "rf" in section and "noise" in section
    assert f"val margin {v['val_margin']} vs noise {v['val_noise']}" in section
    assert f"test margin {v['test_margin']} vs noise {v['test_noise']}" in section
    assert "beats the best reference" not in section


@pytest.mark.regression
def test_fix292_b_the_block_split_warning_says_what_to_do(hsi_npz, tmp_path):
    block = _tiny_design(
        hsi_npz, tmp_path / "b292", "--split", "block", "--block-size", "3", "--patch", "1"
    )
    w = next(x for x in block["warnings"] if "block split" in x)
    assert "--seed" in w and _ACTION.search(w)


@pytest.mark.regression
def test_fix292_b_the_optimistic_test_warning_says_what_to_do(tabular_csv, tmp_path, monkeypatch):
    from dlnet import design_run

    real = design_run._build_folds
    monkeypatch.setattr(design_run, "_build_folds", lambda *a: (real(*a)[0], True))
    out = tmp_path / "o292"
    rc = cli.main(["design", "--data", str(tabular_csv), "--target", "y", "--budget", "200ep",
                   "--topk", "1", "--zoo", "2", "--per-family", "1", "--evolve", "0",
                   "--cv-splits", "2", "--no-proxies", "--threads", "1",
                   "--out", str(out)])  # fmt: skip
    assert rc == 0
    warns = json.loads((out / "leaderboard.json").read_text())["warnings"]
    w = next(x for x in warns if x.startswith("Optimistic test numbers"))
    assert "--cv-splits 1" in w and _ACTION.search(w)


def test_bug_017_both_servers_queue_enough_connections_for_a_burst():
    """qa-stress S3: 32 clients connecting at once got `Connection reset by peer` (7 to 11 of 200
    calls) because ThreadingHTTPServer listens with a backlog of 5."""
    from dlnet import mcp_http, ui_server

    for cls in (mcp_http.Server, ui_server.Server):
        assert cls.request_queue_size >= mcp_http.MAX_CONNECTIONS, cls


@pytest.mark.parametrize("err", ["ENOSPC", "EDQUOT", "EROFS", "EACCES", "EPERM"])
def test_bug_018_a_disk_or_permission_error_outside_the_export_is_one_line(err, capsys):
    """qa-stress S6: a full disk during the search (the run cache) or a read-only workspace ended in
    a Python traceback; it is `E-DISK-WRITE` with the path, like the export (BUG-007)."""
    import errno

    from dlnet.cli_util import CliError

    def boom(argv=None):
        raise OSError(
            getattr(errno, err), os.strerror(getattr(errno, err)), "/ws/runs/x/cache.json"
        )

    from unittest import mock

    with mock.patch.object(cli, "_main", boom), pytest.raises(CliError) as e:
        cli.main(["doctor"])
    assert e.value.error_id == "E-DISK-WRITE" and e.value.code == 1
    assert "/ws/runs/x/cache.json" in e.value.message
    # a permission error can come from a read too: it is not called a write failure
    verb = "no permission for" if err in ("EACCES", "EPERM") else "cannot write"
    assert e.value.message.startswith(verb)
    assert "Traceback" not in capsys.readouterr().err


def test_bug_018_other_os_errors_are_not_swallowed():
    import errno
    from unittest import mock

    def boom(argv=None):
        raise OSError(errno.ECONNRESET, "Connection reset by peer")

    with mock.patch.object(cli, "_main", boom), pytest.raises(OSError):
        cli.main(["doctor"])


def test_bug_018_a_full_disk_during_the_search_is_one_line(tmp_path, monkeypatch):
    import errno

    from dlnet.cli_util import CliError

    csv = _tab_csv(tmp_path / "d.csv")

    def full(self, key, value):
        raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "o" / "cache"))

    monkeypatch.setattr(search.RunCache, "put", full)
    with pytest.raises(CliError) as e:
        cli.main(["design", "-d", str(csv), "-t", "y", "--budget", "30ep", "--topk", "1", "--per-family", "1",
                  "--zoo", "1", "--evolve", "0", "-o", str(tmp_path / "o")])  # fmt: skip
    assert e.value.error_id == "E-DISK-WRITE" and "No space" in e.value.message


@pytest.mark.regression
def test_bug_019_git_commit_refuses_in_an_unresolved_merge(tmp_path):
    """Was: `git commit --all` in a conflicted merge committed the conflict markers, exit 0."""
    import subprocess

    from dlnet.gitops import GitError, commit

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a, check=True):
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e.invalid", *a],
            capture_output=True, text=True, check=check,
        )  # fmt: skip

    git("init", "-q", "-b", "main")
    (repo / "notes.txt").write_text("base\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    git("checkout", "-q", "-b", "other")
    (repo / "notes.txt").write_text("other\n")
    git("commit", "-q", "-am", "other")
    git("checkout", "-q", "main")
    (repo / "notes.txt").write_text("main\n")
    git("commit", "-q", "-am", "main")
    git("merge", "other", check=False)
    before = git("rev-parse", "HEAD").stdout
    with pytest.raises(GitError, match=r"notes\.txt.*dlnet git resolve"):
        commit.commit(repo, "x", all_files=True)
    assert git("rev-parse", "HEAD").stdout == before


@pytest.mark.regression
def test_bug_020_ide_start_names_the_holder_of_a_busy_port(tmp_path, fake_bins, monkeypatch):
    """Was: a busy --port waited 10 s and said code-server did not listen."""
    import socket

    from dlnet import ide

    stub = tmp_path / "bin"
    stub.mkdir()
    marker = tmp_path / "started"
    (stub / "code-server").write_text(f"#!/bin/sh\ntouch {marker}\nexec sleep 30\n")
    (stub / "code-server").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}{os.pathsep}{os.environ.get('PATH', '')}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        with pytest.raises(ide.IdeError, match="in use by") as ei:
            ide.start(tmp_path, port=port)
    assert ei.value.error_id == "E-SERVER-STATE"
    assert not marker.exists()


# ------------------------------------------------- fix-debt: QA 2.5.0 findings that never reached a release


def test_bug_015_sigterm_stops_the_stdio_server_through_its_shutdown_path(tmp_path):
    """BUG-015: SIGTERM killed `dlnet mcp --stdio` on the spot (exit -15, no `svc.close()`), so the
    design job it had started kept running. It now ends like Ctrl-C: jobs are stopped, exit 0."""
    import signal
    import subprocess
    import sys

    p = subprocess.Popen(
        [sys.executable, "-m", "dlnet", "mcp", "--stdio", "--workspace", str(tmp_path / "ws")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n")
    p.stdin.flush()
    assert json.loads(p.stdout.readline())["id"] == 1  # the server is up and serving
    os.kill(p.pid, signal.SIGTERM)
    err = p.stderr.read()
    assert p.wait(timeout=30) == 0
    assert "[mcp] stopping" in err


def test_bug_001_update_names_a_missing_ca_store_instead_of_the_raw_ssl_error(monkeypatch, capsys):
    """BUG-001 (the bare-image part; netutil.tls_context already finds a bundled CA file): on a
    system with no CA store at all `dlnet update` printed urllib's raw CERTIFICATE_VERIFY_FAILED.
    It now says what is missing and how to fix it; other network failures keep their message."""
    import ssl
    import urllib.error

    from dlnet import selfmanage

    def tls(*a, **k):
        raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate verify failed"))

    monkeypatch.setattr(selfmanage, "check", tls)
    assert cli.main(["update", "--check"]) == 2
    err = capsys.readouterr().err
    assert "CA certificates" in err and "SSL_CERT_FILE" in err and "dlnet doctor" in err

    def offline(*a, **k):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(selfmanage, "check", offline)
    assert cli.main(["update", "--check"]) == 2
    err = capsys.readouterr().err
    assert "name resolution failed" in err and "SSL_CERT_FILE" not in err


def test_ux_001_an_epoch_budget_on_cpu_pins_auto_threads_to_one(monkeypatch):
    """UX-001: `-b 400ep` promises the same leaderboard, but --threads 0 follows the machine load,
    and the thread count changes the order of floating-point sums: two identical commands gave
    top-1 0.98779 and 0.99249. An epoch budget on a CPU device resolves auto threads to 1; an
    explicit --threads is honoured; a time budget keeps the idle-CPU default; a GPU is not pinned
    (its arithmetic is not deterministic anyway, so pinning would only cost speed)."""
    import argparse

    import torch

    from dlnet import design_run

    cpu, cuda = torch.device("cpu"), torch.device("cuda")

    def pick(budget, n, dev=cpu):
        return design_run.thread_request(argparse.Namespace(budget=budget, threads=n), dev)

    assert pick("400ep", 0) == (1, True)
    assert pick("400ep", 4) == (4, False)  # the user chose
    assert pick("10m", 0) == (0, False)  # time budget: auto as before (resolved later)
    assert pick("400ep", 0, cuda) == (0, False)  # GPU: not pinned
    assert pick("400ep", 0, torch.device("mps")) == (0, False)


def test_ux_001_the_design_log_says_why_it_pinned_one_thread(tabular_csv, tmp_path, capsys):
    argv = ["design", "--data", str(tabular_csv), "--target", "y", "--topk", "1", "--zoo", "1",
            "--per-family", "1", "--evolve", "0", "--no-proxies", "--device", "cpu",
            "--out", str(tmp_path / "o")]  # fmt: skip
    assert cli.main([*argv, "--budget", "20ep"]) == 0
    line = next(x for x in capsys.readouterr().err.splitlines() if x.startswith("[threads]"))
    assert line.startswith("[threads] 1 ") and "epoch budget" in line and "repeats exactly" in line
    assert (
        cli.main([*argv, "--budget", "20ep", "--threads", "2", "--out", str(tmp_path / "p")]) == 0
    )
    line = next(x for x in capsys.readouterr().err.splitlines() if x.startswith("[threads]"))
    assert line.startswith("[threads] 2 ") and "epoch budget" not in line


def _verdict_text(top, refs, n_val=500, y_val=None, primary="accuracy"):
    v = export.verdict(top, refs, n_val, "classification", primary)
    data = {"primary": primary, "yva": np.asarray(y_val if y_val is not None else [0, 1])}
    md = "\n".join(export._leaderboard_md("classification", data, [_row()], [], v, {}))
    return v, md.split("## Verdict")[-1].split("\n## ")[0]


def test_ux_002_a_top1_far_below_the_reference_is_called_worse_not_just_no_win():
    """UX-002: val 0.18 against a reference at 0.97 read "No significant win ... still valid to
    try". When the margin is negative beyond the noise the verdict now says top1 is worse than the
    reference, with the numbers. The rule (beats_reference) and the JSON fields are unchanged."""
    top, refs = _top(0.18, 0.08, 0.19), [_ref("random_forest", 0.97, 0.98)]
    v, text = _verdict_text(top, refs)
    assert v["beats_reference"] is False and v["val_margin"] < -v["val_noise"]
    assert "worse than the best reference (random_forest)" in text
    assert str(v["val_margin"]) in text and str(v["val_noise"]) in text
    assert "still valid to try" not in text
    assert set(v) == {"beats_reference", "single_seed", "indicative_win", "leaky_split",
                      "test_optimistic", "seed_counts", "unequal_seeds", "val_margin", "val_noise",
                      "test_margin", "test_noise", "top1_val", "best_reference",
                      "best_reference_val", "best_reference_test",
                      "few_units", "paired"}  # fmt: skip  # the last two since 2.20.0

    # a margin inside the noise keeps the old wording
    v, text = _verdict_text(_top(0.84, 0.02, 0.85), [_ref("rf", 0.85, 0.86)])
    assert "No significant win" in text and "worse than" not in text


def test_ux_002_a_top1_at_the_majority_class_score_is_flagged():
    y = [0] * 80 + [1] * 20  # the majority class holds 0.80 of the validation labels
    top, refs = _top(0.80, 0.03, 0.8), [_ref("rf", 0.95, 0.95)]
    _, text = _verdict_text(top, refs, y_val=y)
    assert "majority-class score 0.8" in text and "not better than always predicting" in text
    _, text = _verdict_text(_top(0.9, 0.03, 0.9), [_ref("rf", 0.95, 0.95)], y_val=y)
    assert "majority-class" not in text
    # balanced accuracy: chance is 1 / classes
    _, text = _verdict_text(_top(0.5, 0.03, 0.5), [_ref("rf", 0.9, 0.9)], y_val=y,
                            primary="balanced_accuracy")  # fmt: skip
    assert "chance score 0.5" in text
    # no chance score for other metrics or for multi-output labels: no flag, no crash
    _, text = _verdict_text(_top(-1.0, 0.1, -1.0), [_ref("rf", -0.5, -0.5)], primary="neg_rmse")
    assert "chance" not in text and "majority" not in text
    _, text = _verdict_text(top, refs, y_val=np.zeros((4, 2), dtype=int))
    assert "majority" not in text


def test_ux_004_the_package_report_says_how_to_run_its_tests(tabular_csv, tmp_path):
    out = tmp_path / "o"
    _tiny_design(tabular_csv, out, "--target", "y")
    report = next(out.glob("top1_*/report.md")).read_text()
    assert "pip install pytest" in report and "pytest tests" in report


def test_fix292_e_a_different_seed_gives_a_different_block_layout(hsi_npz):
    """The block-split warning tells the user to repeat the design with another --seed. Checked
    end to end through the plugin (args.seed -> hsi_data.build -> make_split): the train / val /
    test pixels differ between seeds, and the same seed repeats exactly."""
    plugin = plugins.get_plugin("hsi")
    parser = cli.build_parser()

    def split_of(seed):
        a = parser.parse_args(["design", "--data", str(hsi_npz), "--split", "block",
                               "--block-size", "3", "--patch", "1", "--seed", str(seed)])  # fmt: skip
        d = plugin.prepare(a)
        return [d["Xnp"][k].tobytes() for k in ("tr", "va", "te")]  # which pixels went where

    assert split_of(1) == split_of(1)
    assert split_of(1) != split_of(2)


def test_ux_002_the_original_story_single_seed_far_below_the_reference():
    """UX-002 as reported: 25ep, ONE run, val 0.18122 +/- 0.08113 against random_forest at
    0.96901 (margin -0.78779). The single-seed text said only "the margins do not exceed the noise"
    and hid that top1 is far below. It keeps its caveat, declares no win, and now says so. The
    optimistic and leaky texts get the same sentence."""
    top, refs = _top(0.18122, 0.08113, 0.18931), [_ref("random_forest", 0.96901, 0.98098)]
    for kw in ({"seed_counts": [1, 1]}, {"test_optimistic": True}, {"leaky_split": True}):
        v = export.verdict(top, refs, 1000, "classification", **kw)
        data = {"primary": "accuracy", "yva": np.asarray([0, 1])}
        md = "\n".join(export._leaderboard_md("classification", data, [_row()], [], v, {}))
        text = md.split("## Verdict")[-1].split("\n## ")[0]
        assert v["beats_reference"] is False and v["val_margin"] < -v["val_noise"]
        assert "below the reference by more than the noise estimate" in text, kw
        assert "0.96901" in text
    v = export.verdict(top, refs, 1000, "classification", seed_counts=[1, 1])
    md = "\n".join(export._leaderboard_md("classification", data, [_row()], [], v, {}))
    assert "Indicative, single seed" in md and "No win is declared" in md
    # a single seed inside the noise does not get the sentence
    v = export.verdict(_top(0.84, 0.02, 0.85), [_ref("rf", 0.85, 0.86)], 500, "classification",
                       seed_counts=[1, 1])  # fmt: skip
    md = "\n".join(export._leaderboard_md("classification", data, [_row()], [], v, {}))
    assert "below the reference" not in md


# ---- merge of the Examples and Toolbox pages (2.10): review findings ----------------------------
import test_ui as _test_ui

_ui_fixture = _test_ui.ui  # the dashboard server fixture of test_ui.py
ui = _ui_fixture


def _ui_post(srv, port, path, body):
    return _test_ui._req(port, "POST", path, body, {"X-DLNet-Token": srv.app.token})


def test_examples_open_refuses_a_name_that_would_break_the_project_files(ui, tmp_path):
    srv, port = ui
    ok = {"id": "tabular/sample_classification", "dest": str(tmp_path / "a")}
    st, b = _ui_post(srv, port, "/api/examples/open", {**ok, "name": "x\nevil: 1"})
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"
    assert not (tmp_path / "a").exists()


def test_examples_open_refuses_a_relative_destination(ui):
    srv, port = ui
    st, b = _ui_post(srv, port, "/api/examples/open",
                     {"id": "tabular/sample_classification", "dest": "relative/dir"})  # fmt: skip
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"


def test_examples_open_refuses_a_github_target_that_looks_like_an_option(ui, tmp_path):
    srv, port = ui
    st, b = _ui_post(srv, port, "/api/examples/open", {"id": "tabular/sample_classification",
                     "dest": str(tmp_path / "a"), "github": "-x/y"})  # fmt: skip
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"


def test_examples_registry_naming_an_unknown_example_does_not_break_the_gallery(ui, tmp_path):
    import json

    srv, port = ui
    (tmp_path / "gone").mkdir()
    reg = srv.app.ws.root / "examples" / "opened.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"opened": [{"example_id": "no/such", "name": "n",
                   "dest": str(tmp_path / "gone"), "opened": 1}]}), encoding="utf-8")  # fmt: skip
    st, body = _test_ui._req(port, "GET", "/api/examples", None, {"X-DLNet-Token": srv.app.token})
    assert st == 200 and body["mine"] == []


def test_toolbox_sanitiser_drops_elements_outside_the_svg_namespace():
    from dlnet import ui_toolbox

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:h="http://www.w3.org/1999/xhtml">'
           '<h:img src="http://evil/x.png"/><rect width="1" height="1"/></svg>')  # fmt: skip
    out = ui_toolbox.sanitize_svg(svg)
    assert "evil" not in out and "img" not in out and "<rect" in out


def test_examples_run_run_all_and_runall_use_the_frozen_program_not_python(
    ui, tmp_path, monkeypatch
):
    """Installed rpm/deb/setup.exe: sys.executable is the dlnet program, so `dlnet example.py` or
    `dlnet -c ...` would fail; the scripts go through its `run-script` command."""
    import subprocess
    import sys
    from pathlib import Path

    from dlnet import example_runall

    srv, port = ui
    ok = _ui_post(srv, port, "/api/examples/open",
                  {"id": "tabular/sample_classification", "dest": str(tmp_path / "f")})  # fmt: skip
    assert ok[0] == 200
    folder = str((tmp_path / "f").resolve())
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/dlnet/dlnet")
    seen = []
    monkeypatch.setattr(srv.app.svc.jobs, "submit",
                        lambda kind, argv, **kw: seen.append(argv) or type("J", (), {"id": "j1"})())  # fmt: skip
    assert _ui_post(srv, port, "/api/examples/run", {"path": folder})[0] == 200
    assert _ui_post(srv, port, "/api/examples/run_all", {})[0] == 200
    assert seen[0] == ["/opt/dlnet/dlnet", "run-script", "example.py"]
    script = Path(seen[1][2])
    assert seen[1][:2] == ["/opt/dlnet/dlnet", "run-script"] and seen[1][3:] == [folder]
    assert "-c" not in seen[1] and "example_runall" in script.read_text()
    calls = []
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **kw: calls.append(argv) or type("R", (), {"returncode": 0})())  # fmt: skip
    assert example_runall.main([folder]) == 0
    assert calls == [["/opt/dlnet/dlnet", "run-script", "example.py"]]


def test_opened_registry_is_replaced_atomically(ui, tmp_path, monkeypatch):
    import os

    srv, port = ui
    reg = srv.app.ws.root / "examples" / "opened.json"
    assert _ui_post(srv, port, "/api/examples/open",
                    {"id": "tabular/sample_classification", "dest": str(tmp_path / "a")})[0] == 200  # fmt: skip
    before = reg.read_text()

    def boom(src, dst):
        raise OSError("crash between write and replace")

    monkeypatch.setattr(os, "replace", boom)
    _ui_post(srv, port, "/api/examples/open",
             {"id": "tabular/sample_classification", "dest": str(tmp_path / "b")})  # fmt: skip
    assert reg.read_text() == before  # the old list is intact


# ----------------------------------------------------------------------------- doctor ports (v2.11.0)
def test_doctor_reports_a_port_held_by_dlnet_itself_as_running(monkeypatch):
    """`dlnet doctor` warned "in use: dashboard port 8780 (dlnet (pid 130)) ... stop that program"
    while DLNet's own dashboard ran: advice to kill DLNet. Only another program is a warning."""
    import socket

    from dlnet import doctor, selfmanage

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    busy = s.getsockname()[1]
    try:
        monkeypatch.setattr(doctor, "PORTS", {"dashboard": busy})
        monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 130)
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "/usr/bin/python3 -m dlnet ui")
        (c,) = doctor.check_ports()
        assert c["status"] == "ok" and "running" in c["detail"] and not c["fix"]
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "/usr/bin/dlnet ui")
        assert doctor.check_ports()[0]["status"] == "ok"
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "/usr/bin/nginx -g daemon")
        (c,) = doctor.check_ports()
        assert c["status"] == "warn" and "nginx" in c["detail"] and "stop that program" in c["fix"]
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "nginx")
        monkeypatch.setattr(selfmanage, "listener_pid", lambda p: os.getpid())
        assert doctor.check_ports()[0]["status"] == "ok"  # the dashboard asking about itself
        monkeypatch.setattr(doctor, "PORTS", {"dashboard": busy, "mcp": 1})
        (c,) = doctor.check_ports()
        assert c["status"] == "ok" and "running" in c["detail"] and "free: mcp 1" in c["detail"]
        monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 7)
        monkeypatch.setattr(doctor, "PORTS", {"dashboard": busy, "mcp": busy})
        (c,) = doctor.check_ports()
        assert c["status"] == "warn" and "running" not in c["detail"]
    finally:
        s.close()


def test_doctor_says_whether_leafgit_is_installed_and_that_the_ports_do_not_clash(monkeypatch):
    import socket

    from dlnet import doctor, ports, selfmanage

    monkeypatch.setattr(
        doctor.shutil, "which", lambda t: "/usr/bin/leafgit" if t == "leafgit" else None
    )
    (c,) = doctor.check_leafgit()
    assert c["status"] == "ok" and "installed (/usr/bin/leafgit)" in c["detail"]
    assert "8765" in c["detail"] and "no conflict" in c["detail"]
    monkeypatch.setattr(doctor.shutil, "which", lambda t: None)
    assert "not installed" in doctor.check_leafgit()[0]["detail"]
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    monkeypatch.setattr(ports, "LEAFGIT", s.getsockname()[1])
    try:
        monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 5)
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "/usr/bin/python -m leafgit serve")
        (c,) = doctor.check_leafgit()
        assert c["status"] == "ok" and "running" in c["detail"]
        monkeypatch.setattr(selfmanage, "cmdline", lambda p: "/usr/bin/nginx")
        (c,) = doctor.check_leafgit()
        assert c["status"] == "warn" and "nginx" in c["detail"]
        monkeypatch.setattr(doctor, "PORTS", {"mcp": s.getsockname()[1]})
        (c,) = doctor.check_leafgit()
        assert c["status"] == "warn" and "mcp" in c["detail"]
    finally:
        s.close()


def test_bug_021_no_install_hint_names_the_dlnet_package_of_an_index():
    """`dlnet` is not on PyPI (releases are on GitHub and npm): `pip install "dlnet[notebook]"` fails
    today, and would install a stranger's package the day somebody registers the name."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    texts = [
        p
        for p in [*root.glob("dlnet/**/*"), *root.glob("doc/*.md"), root / "README.md"]
        if p.suffix in (".py", ".md", ".json", ".js") and p.is_file()
    ]  # fmt: skip
    # allowed: `pip install "dlnet[design] @ <wheel url>"`, a local path or a wheel file
    bad = re.compile(r"""pip install (?:-\S+ )*[\\'"]*dlnet(?:\[\w+\])?(?!\s*@|[\w/\[-])""")
    hits = [f"{p.relative_to(root)}: {m.group(0)}" for p in texts for m in bad.finditer(p.read_text(encoding="utf-8"))]  # fmt: skip
    assert len(texts) > 200 and hits == []
    assert bad.search('pip install "dlnet[notebook]"') and bad.search("pip install -U dlnet")
    assert not bad.search('pip install "dlnet[design] @ https://x/y.whl"')
    assert not bad.search("pip install dlnet-2.10.0-py3-none-any.whl")


def test_bug_021_the_installed_program_does_not_advise_pip_for_notebook_packages(monkeypatch):
    import sys

    from dlnet.notebook import sync

    with pytest.raises(sync.MissingNotebookExtra, match="pip install no_such_pkg_a no_such_pkg_b$"):
        sync.require_notebook_extra("no_such_pkg_a", "no_such_pkg_b")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    with pytest.raises(sync.MissingNotebookExtra) as e:
        sync.require_notebook_extra("no_such_pkg_a")
    assert "pip install" not in str(e.value) and "dlnet run-script example.py" in str(e.value)


def test_ux_006_project_check_outside_git_says_what_to_do(tmp_path, capsys):
    """`dlnet project new NAME` without --git, then `project check`, printed git's raw
    'fatal: not a git repository (or any of the parent directories): .git'."""
    from dlnet.gitops import GitError
    from dlnet.gitops.repo import repo_root

    assert cli.main(["project", "new", "thesis", "--dest", str(tmp_path)]) == 0
    assert "git init" in capsys.readouterr().out  # `project check` and `exp` need a repository
    folder = tmp_path / "thesis"
    with pytest.raises(cli.CliError, match=r"thesis is not a git repository.*git init") as e:
        cli.main(["project", "check", "--repo", str(folder)])
    assert e.value.error_id == "E-GITOPS" and "fatal" not in str(e.value)
    assert cli.main(["project", "new", "with-git", "--dest", str(tmp_path), "--git"]) == 0
    assert "git init" not in capsys.readouterr().out
    # a repository git refuses for another reason keeps git's own message
    (folder / ".git").mkdir()
    with pytest.raises(GitError) as raw:
        repo_root(folder)
    assert "git init" not in str(raw.value)


def _ci_local_gate(tmp_path, monkeypatch, run_effect=None):
    """ci_local.py loaded with ROOT = a temp worktree; `run_effect(cmd)` runs in place of a real
    `podman run` (the other podman calls go to the `fake_bins` stub)."""
    import importlib.util
    import subprocess as sp
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "ci_local_gate", Path(__file__).resolve().parent.parent / "scripts" / "ci_local.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    wt = tmp_path / "wt"
    wt.mkdir()
    monkeypatch.setattr(mod, "ROOT", wt)
    real = sp.run

    def fake_run(cmd, **kw):
        if run_effect and cmd[:2] == ["podman", "run"]:
            return run_effect(cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    return mod


def test_ci_local_podman_container_is_named_init_and_labelled(tmp_path, monkeypatch, fake_bins):
    """2.11.0: the gate container ran as an unnamed Python PID 1 (ignores SIGTERM) and could not be
    found again. It now has `--init`, a name and a label derived from the worktree path."""
    mod = _ci_local_gate(tmp_path, monkeypatch)
    assert mod.in_podman(["--podman", "--quick"]) == 0
    run = next(c for c in fake_bins.calls("podman") if c[0] == "run")
    assert "--init" in run and "--rm" in run
    assert run[run.index("--name") + 1] == mod.gate_name()
    assert run[run.index("--label") + 1] == f"dlnet.gate={mod.ROOT}"
    assert not any(c[0] == "stop" for c in fake_bins.calls("podman"))  # a normal end stops nothing


def test_ci_local_podman_refuses_a_second_gate_on_the_same_worktree(
    tmp_path, monkeypatch, fake_bins, capsys
):
    """2.11.0: a second `--podman` gate relabelled the tree with `:Z` and the first one died with
    PermissionError on /src. It is now refused at once: container, start time, how to stop it,
    and how to clean up an orphan of a SIGKILLed ci_local.py. No build, no run."""
    mod = _ci_local_gate(tmp_path, monkeypatch)
    name = mod.gate_name()
    fake_bins.script("podman", stdout=f"{name}\t2026-12-23 10:00:00 +0000 UTC\n", args=["ps"])
    assert mod.in_podman(["--podman", "--quick"]) == 2
    err = capsys.readouterr().err
    assert name in err and "2026-12-23 10:00:00" in err
    assert f"podman stop {name}" in err and f"podman rm -f {name}" in err
    assert [c[0] for c in fake_bins.calls("podman")] == ["ps"]


def test_ci_local_podman_refusal_without_a_start_time_still_names_the_container(
    tmp_path, monkeypatch, fake_bins, capsys
):
    mod = _ci_local_gate(tmp_path, monkeypatch)
    fake_bins.script("podman", stdout=f"{mod.gate_name()}\n", args=["ps"])
    assert mod.in_podman(["--podman"]) == 2
    assert "unknown time" in capsys.readouterr().err


def test_ci_local_podman_gate_names_differ_per_worktree(tmp_path, monkeypatch, fake_bins):
    mod = _ci_local_gate(tmp_path, monkeypatch)
    first = mod.gate_name()
    monkeypatch.setattr(mod, "ROOT", tmp_path / "other")
    assert mod.gate_name() != first and mod.gate_name().startswith("dlnet-gate-")


def test_ci_local_podman_stops_the_container_on_sigterm_and_exceptions(
    tmp_path, monkeypatch, fake_bins
):
    """2.11.0: SIGTERM, Ctrl-C or an exception in ci_local.py left the container running as an
    orphan. They now run `podman stop <name>`; the SIGTERM handler is put back afterwards."""
    import os
    import signal

    def term(cmd):
        os.kill(os.getpid(), signal.SIGTERM)

    mod = _ci_local_gate(tmp_path, monkeypatch, term)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exc:
        mod.in_podman(["--podman", "--quick"])
    assert exc.value.code == 128 + signal.SIGTERM
    stops = [c for c in fake_bins.calls("podman") if c[0] == "stop"]
    assert stops == [["stop", "-t", "10", mod.gate_name()]]
    assert signal.getsignal(signal.SIGTERM) is before

    def boom(cmd):
        raise KeyboardInterrupt

    (tmp_path / "b").mkdir()
    mod = _ci_local_gate(tmp_path / "b", monkeypatch, boom)
    with pytest.raises(KeyboardInterrupt):
        mod.in_podman(["--podman"])
    assert len([c for c in fake_bins.calls("podman") if c[0] == "stop"]) == 2


def test_ci_local_podman_full_and_coverage_are_one_container(tmp_path, monkeypatch, fake_bins):
    mod = _ci_local_gate(tmp_path, monkeypatch)
    assert mod.in_podman(["--podman", "--full", "--coverage"]) == 0
    assert [c[0] for c in fake_bins.calls("podman")].count("run") == 1


def _bug_024_models():
    """Every HSI family of the plugin and every 'map' preset, as the search builds them."""
    from dlnet.zoo import core as zcore
    from dlnet.zoo import families, presets

    dims, n_cls = (8, 9, 9), 5
    for fam in families.HSI:
        cfg = {"family": fam, "patch": 9, "width": 16, "depth": 1, "dropout": 0.0}
        cfg.update(size="tiny")
        try:
            families.complete(cfg, "hsi", dims, n_cls)
        except (RuntimeError, ValueError):
            continue
        yield f"family:{fam}", zcore.build_model(cfg)
    for name, spec in presets.presets("map", dims, "cls", 8).items():
        cfg = {"family": "preset", "spec": spec, "head": "cls", "out_dim": n_cls}
        cfg["input"] = {"kind": "map", "dims": list(dims)}
        try:
            yield f"preset:{name}", zcore.build_model(cfg)
        except (RuntimeError, ValueError):
            continue


def test_bug_024_channels_last_keeps_5d_weights_and_every_hsi_network_runs():
    """On CUDA `model.to(memory_format=channels_last)` raised 'required rank 4 tensor' for any
    network with a Conv3d: SSRN, SSFTT, HybridSN, CNN3D, FNO2d, FAHM were all dropped."""
    import torch

    seen, conv3d = 0, 0
    for name, model in _bug_024_models():
        has5 = any(p.dim() == 5 for p in model.parameters())
        if has5:
            with pytest.raises(RuntimeError, match="rank 4"):
                model.to(memory_format=torch.channels_last)  # the old call
        core.to_channels_last(model)
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                assert m.weight.is_contiguous(memory_format=torch.channels_last) or (
                    m.weight.shape[2] == m.weight.shape[3] == 1
                ), name
        x = torch.randn(3, 8, 9, 9).contiguous(memory_format=torch.channels_last)
        model.train()
        out = model(x)
        out.float().sum().backward()
        assert out.shape[0] == 3, name
        seen += 1
        conv3d += has5
    assert seen >= 30 and conv3d >= 4


def test_bug_024_trainer_uses_the_function_and_the_warning_names_the_errors():
    from dlnet import design_run

    failed = [
        {"candidate": "ssrn (family)", "error": "RuntimeError: required rank 4 tensor"},
        {"candidate": "ssftt (family)", "error": "RuntimeError: required rank 4 tensor"},
        {"candidate": "cnn1d (family)", "error": "non-finite validation score (nan)"},
    ]
    data = {"warnings": []}
    chosen = [{"n_seeds": 2, "epochs": 20, "cfg": {"family": "x"}}]
    w = " ".join(design_run._warnings(data, chosen, failed))
    assert "3 candidate(s) failed or diverged" in w
    assert "ssrn" in w and "ssftt" in w and "required rank 4 tensor" in w
    assert "cnn1d" not in w  # divergence is not an exception
    only_div = " ".join(design_run._warnings(data, chosen, failed[2:]))
    assert "first error" not in only_div


def test_bug_024_warning_lists_at_most_eight_families():
    from dlnet import design_run

    failed = [{"candidate": f"fam{i} (family)", "error": "ValueError: boom"} for i in range(10)]
    chosen = [{"n_seeds": 2, "epochs": 20, "cfg": {"family": "x"}}]
    w = " ".join(design_run._warnings({}, chosen, failed))
    assert (
        "fam7" in w and "fam8" not in w and "and more" in w and "the first error: ValueError" in w
    )


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("| NVIDIA-SMI 570.86   Driver Version: 570.86   CUDA Version: 12.8 |", 12.8),
        ("| NVIDIA-SMI 620.85   Driver Version: 620.85   CUDA UMD Version: 13.5 |", 13.5),
        ("NVIDIA-SMI version  : 620.85\nCUDA UMD version    : 13.5\n", 13.5),
        ("Driver Version                            : 620.85\nCUDA Version                              : 13.5 [Deprecated: use UMD]\n", 13.5),
        ("cuda umd VERSION : 13.2", 13.2),
        ("nothing here", None),
    ],
)  # fmt: skip
def test_bug_022_the_cuda_version_of_the_driver_is_read_in_every_form(text, want):
    from dlnet import envsetup

    assert envsetup.parse_cuda_version(text) == want


def test_bug_022_scan_falls_back_to_version_and_query_outputs_and_never_says_older(monkeypatch):
    from dlnet import envsetup

    def fake(cmd, timeout=30, env=None):
        if cmd[0] != "nvidia-smi":
            return 127, ""
        if len(cmd) > 1 and cmd[1].startswith("--query"):
            return 0, "0, NVIDIA GeForce RTX 3060, 12288, 620.85.02\n"
        if cmd[1:] == ["--version"]:
            return 0, "NVIDIA-SMI version  : 620.85.02\nCUDA UMD version    : 13.5\n"
        return 0, "| NVIDIA-SMI 620.85.02  Driver Version: 620.85.02  CUDA Whatever: ? |"

    monkeypatch.setattr(envsetup, "_run", fake)
    assert envsetup.scan_nvidia()["cuda_max"] == 13.5

    def unknown(cmd, timeout=30, env=None):
        return fake(cmd) if cmd[-1].startswith("--format") else (0, "garbage")

    monkeypatch.setattr(envsetup, "_run", unknown)
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    p = envsetup.plan()
    assert p["wheel"] == "cpu" and "could not read the CUDA version" in p["reason"]
    assert "older than" not in p["reason"]


def _bug_023_scan(cuda, kind="cuda"):
    return {"kind": kind, "gpus": [{"name": "g", "driver": "620.85"}], "cuda_max": cuda,
            "torch": "2.15.0", "env_dir": "/e"}  # fmt: skip


@pytest.mark.parametrize(
    ("cuda", "tag", "torch"),
    [(13.5, "cu134", "2.15.0"), (13.4, "cu134", "2.15.0"), (13.3, "cu132", "2.15.0"),
     (13.2, "cu132", "2.15.0"), (13.1, "cu130", "2.14.1"), (13.0, "cu130", "2.14.1"),
     (12.9, "cu126", "2.14.1"), (12.6, "cu126", "2.14.1")],
)  # fmt: skip
def test_bug_023_the_first_row_of_the_table_the_driver_can_run(cuda, tag, torch):
    from dlnet import envsetup

    p = envsetup.plan(_bug_023_scan(cuda))
    assert (p["wheel"], p["torch"], p["gpu_wheel"]) == (tag, torch, True)
    assert p["index"].endswith(f"/whl/{tag}")
    if torch != "2.15.0":
        assert (
            "torch 2.14.1, the newest build for this driver; DLNet is tested with 2.15.0"
            in p["reason"]
        )
    else:
        assert "tested with" not in p["reason"]


def test_bug_023_rocm_old_driver_and_wheel_option():
    from dlnet import envsetup

    r = envsetup.plan(_bug_023_scan(None, "rocm"))
    assert (
        r["wheel"] == "rocm7.2" and r["torch"] == "2.14.1" and "tested with 2.15.0" in r["reason"]
    )
    old = envsetup.plan(_bug_023_scan(12.4))
    assert old["wheel"] == "cpu" and "CUDA 12.6 or newer" in old["reason"]
    for tag in ("cu134", "cu132", "cu130", "cu126", "rocm7.2", "cpu"):
        assert tag in envsetup.WHEELS
        assert envsetup.plan(_bug_023_scan(None, "cpu"), wheel=tag)["wheel"] == tag
    forced = envsetup.plan(_bug_023_scan(None, "cpu"), wheel="cu130")
    assert forced["torch"] == "2.14.1" and "--wheel" in forced["reason"]
    with pytest.raises(envsetup.EnvError, match=r"unknown wheel 'cu128'.*cu134.*cu126.*rocm7\.2"):
        envsetup.plan(_bug_023_scan(None, "cpu"), wheel="cu128")


def test_bug_023_the_table_starts_with_the_torch_pin_of_requirements_txt():
    """A torch bump in requirements.txt must bump the first row of the table too."""
    from pathlib import Path

    from dlnet import envsetup

    reqs = (Path(__file__).resolve().parent.parent / "requirements.txt").read_text()
    pin = re.search(r"^torch==([\d.]+)", reqs, re.MULTILINE).group(1)
    assert envsetup.WHEEL_TABLE[0][2] == pin == envsetup.DLNET_TORCH
    needs = [row[0] for row in envsetup.WHEEL_TABLE]
    assert needs == sorted(needs, reverse=True)  # "the first row the driver can run" is the newest


@pytest.fixture
def frozen_program(monkeypatch):
    """The installed program: sys.frozen is set and sys.executable is `dlnet` itself."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/dlnet/dlnet")


def test_bug_025_mcp_example_run_starts_the_frozen_program_not_dash_m(
    frozen_program, tmp_path, monkeypatch
):
    from dlnet import mcp_tools

    seen = []

    class Jobs:
        def submit(self, kind, cmd, **kw):
            seen.append(cmd)
            return "job"

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=1)
    try:
        # a shipped example: since BUG-274 the sandbox refuses a folder that is not a copy of one
        _copy_shipped_example(tmp_path / "ws" / "ex")
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        svc._jobs = Jobs()
        monkeypatch.setattr(svc, "_wait", lambda *a, **k: {"state": "done"})
        svc._example_run({"path": "ex", "timeout": 5}, None, None)
    finally:
        svc._jobs = None  # the fake has no shutdown
        svc.close()
    assert seen[0][:3] == ["/opt/dlnet/dlnet", "example", "run"] and "-m" not in seen[0]


def test_bug_025_stdio_command_of_the_frozen_program_has_no_dash_m(frozen_program, monkeypatch):
    from dlnet import mcp_clients

    monkeypatch.setattr(mcp_clients.shutil, "which", lambda name: None)
    assert mcp_clients.stdio_command("/w") == (
        "/opt/dlnet/dlnet",
        ["mcp", "--stdio", "--workspace", "/w"],
    )


def test_bug_025_statusline_of_the_frozen_program_runs_through_run_script(frozen_program, tmp_path):
    cfg = tmp_path / "cfg"
    cmd = json.loads(usage_claude_statusline(cfg))["statusLine"]["command"]
    assert cmd.startswith("/opt/dlnet/dlnet run-script ")
    script = (cfg / "status" / "claude_statusline.py").read_text(encoding="utf-8")
    assert not script.startswith("#!/opt/dlnet/dlnet")


def usage_claude_statusline(cfg):
    from dlnet.chat import usage

    return usage.claude_statusline_settings(cfg)


def test_bug_025_env_probe_never_runs_dash_c_through_the_frozen_program(
    frozen_program, monkeypatch
):
    from dlnet import envsetup

    calls = []

    def fake(cmd, timeout=30, env=None):
        calls.append(cmd)
        if cmd[1] == "run-script":
            body = Path(cmd[2]).read_text(encoding="utf-8")
            assert "import json,torch" in body or "torch.randn" in body
            return 0, '{"version": "2.15.0+cpu", "available": false}' if "json" in body else "1.0"
        return 2, "usage: dlnet [-h] ..."  # what `dlnet -c` printed

    monkeypatch.setattr(envsetup, "_run", fake)
    assert envsetup.probe_torch()["version"] == "2.15.0+cpu"
    assert envsetup._matmul(Path("/x")) is True
    assert all("-c" not in c for c in calls) and all(c[1] == "run-script" for c in calls)
    assert not Path(calls[0][2]).exists()  # the temporary script is removed


def test_bug_025_jupyter_of_the_frozen_program_is_not_started_with_dash_m(
    frozen_program, monkeypatch
):
    from dlnet import example_cli

    monkeypatch.setattr(example_cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(example_cli.importlib.util, "find_spec", lambda name: object())
    with pytest.raises(cli.CliError) as e:
        example_cli._jupyter_command()
    assert e.value.error_id == "E-JUPYTER-MISSING"


def test_bug_025_every_use_of_sys_executable_is_in_service_or_on_the_list():
    """The installed program's sys.executable is `dlnet` itself: a new use must be justified."""
    from pathlib import Path as P

    allowed = {
        "dlnet/service.py": "the one place that knows how to start DLNet again (service.python)",
        "dlnet/selfmanage.py": "pip commands only for non-frozen installs; the frozen kind is detected from it",
        "dlnet/envsetup.py": "_python_cmd handles the frozen program (run-script); pip only when not frozen",
        "dlnet/colab_runner.py": "code that runs on Colab, not in the installed program",
        "dlnet/notebook/baselines.py": "a cell of the notebook, guarded for the frozen program",
        "dlnet/example_cli.py": "guarded: not used when frozen",
        "dlnet/mcp_clients.py": "guarded: the frozen program is registered as itself",
        "dlnet/chat/usage.py": "guarded: the frozen program runs the script through run-script",
        "dlnet/exp/gate.py": "guarded: with the frozen program the project's tests run in a Python on PATH",
        "dlnet/gpuenv.py": "the frozen program names itself as launcher; the rest is `not frozen`",
        "dlnet/handover.py": "the frozen program names itself as launcher of the environment",
        "dlnet/pack_verify.py": "python_cmd/dlnet_cmd: the frozen program runs scripts with run-script",
        "dlnet/importers/_deps.py": "a pip command in a message; the frozen program gets another message",
    }
    root = P(__file__).resolve().parent.parent / "dlnet"
    users = {
        str(f.relative_to(root.parent))
        for f in root.rglob("*.py")
        if "sys.executable" in f.read_text(encoding="utf-8")
    }
    assert users <= set(allowed), f"unlisted use of sys.executable: {sorted(users - set(allowed))}"
    for name in users - {"dlnet/service.py", "dlnet/selfmanage.py", "dlnet/colab_runner.py"}:
        assert "frozen" in (root.parent / name).read_text(encoding="utf-8"), name


@pytest.fixture
def no_git(tmp_path, monkeypatch):
    """A machine without git: PATH is an empty folder."""
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    return empty


@pytest.mark.parametrize(
    ("system", "osr", "want"),
    [
        ("Linux", "ID=fedora\n", "sudo dnf install git"),
        ("Linux", 'ID="rhel"\nID_LIKE="fedora"\n', "sudo dnf install git"),
        ("Linux", "ID=ubuntu\nID_LIKE=debian\n", "sudo apt install git"),
        ("Linux", "ID=arch\n", "package manager"),
        ("Windows", "", "winget install --id Git.Git -e"),
        ("Darwin", "", "xcode-select --install"),
    ],
)
def test_bug_026_the_message_says_how_to_install_git_on_this_platform(
    system, osr, want, tmp_path, monkeypatch
):
    from dlnet import cli_util
    from dlnet.gitops import repo

    f = tmp_path / "os-release"
    f.write_text(osr, encoding="utf-8")
    monkeypatch.setattr(cli_util, "OS_RELEASE", f)
    monkeypatch.setattr(cli_util.platform, "system", lambda: system)
    assert want in repo.git_install_hint()


def test_bug_026_a_git_command_without_git_says_git_is_not_installed(no_git, tmp_path, capsys):
    from dlnet.gitops import repo

    with pytest.raises(repo.GitNotInstalled) as e:
        repo.run_git(tmp_path, ["status"])
    assert "git is not installed" in str(e.value)
    for argv in (
        ["git", "commit", "-m", "x", "--repo", str(tmp_path)],
        ["worktree", "add", "x", "--repo", str(tmp_path)],
        ["project", "new", "p", "--dest", str(tmp_path), "--git"],
        ["project", "check", "--repo", str(tmp_path)],
    ):
        with pytest.raises(cli.CliError) as c:
            cli.main(argv)
        assert c.value.error_id == "E-GIT-MISSING", argv
        assert "git is not installed" in str(c.value) and "file not found" not in str(c.value)


def test_bug_026_a_missing_cwd_is_still_a_missing_file_not_a_missing_git(tmp_path):
    from dlnet.gitops import repo

    with pytest.raises(FileNotFoundError):
        repo.run_git(tmp_path / "gone", ["status"])  # git is on PATH here


def test_bug_026_windows_gives_no_filename_so_the_path_decides(no_git, tmp_path, monkeypatch):
    """On Windows the FileNotFoundError of subprocess has filename None."""
    import subprocess

    from dlnet.gitops import repo

    def run(*a, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(repo.GitNotInstalled):
        repo.run_git(tmp_path, ["status"])
    monkeypatch.setattr(repo.shutil, "which", lambda name, path=None: "/usr/bin/git")
    with pytest.raises(FileNotFoundError):  # git exists: the error is about something else
        repo.run_git(tmp_path, ["status"])


@pytest.mark.parametrize("filename", [None, "git"])
def test_bug_026_any_other_git_call_that_misses_git_gets_the_same_message(
    filename, no_git, monkeypatch
):
    def boom(argv=None):
        raise FileNotFoundError(2, "No such file or directory", filename)

    monkeypatch.setattr(cli, "_main", boom)
    with pytest.raises(cli.CliError) as e:
        cli.main(["version"])
    assert e.value.error_id == "E-GIT-MISSING" and "git is not installed" in str(e.value)


def test_bug_026_a_missing_data_file_is_not_blamed_on_git(monkeypatch):
    def boom(argv=None):
        raise FileNotFoundError(2, "No such file or directory", "data.csv")

    monkeypatch.setattr(cli, "_main", boom)
    with pytest.raises(cli.CliError) as e:
        cli.main(["version"])
    assert e.value.error_id == "E-FILE-MISSING"
    monkeypatch.setattr(
        cli, "_git_on_path", lambda: True
    )  # git is there: filename None is no git issue
    monkeypatch.setattr(
        cli, "_main", lambda argv=None: (_ for _ in ()).throw(FileNotFoundError(2, "x"))
    )
    with pytest.raises(cli.CliError) as e2:
        cli.main(["version"])
    assert e2.value.error_id == "E-FILE-MISSING"


def test_bug_026_the_dashboard_shows_the_same_message(no_git, tmp_path):
    from dlnet import projects_service
    from dlnet.gitops import repo
    from dlnet.service import ServiceError

    @projects_service.guard
    def fn():
        repo.run_git(tmp_path, ["status"])

    with pytest.raises(ServiceError) as e:
        fn()
    assert e.value.error_id == "E-GIT-MISSING" and "git is not installed" in str(e.value)


def test_bug_026_the_packages_recommend_git():
    root = Path(__file__).resolve().parent.parent / "packaging" / "linux"
    assert re.search(r"^Recommends:.*\bgit\b", (root / "control").read_text(), re.MULTILINE)
    assert re.search(r"^Recommends:\s*git\b", (root / "dlnet.spec.in").read_text(), re.MULTILINE)


def test_bug_027_exported_tests_pass_from_another_folder(tmp_path, tabular_csv):
    """`python -m pytest <pkg>/tests -q` from another folder failed with
    `ModuleNotFoundError: No module named 'model'` although the guide says every command of a
    package runs from any folder. train.py and predict.py already did (test_package_inference)."""
    import subprocess

    out = tmp_path / "o"
    argv = ["design", "--data", str(tabular_csv), "--target", "y", "--out", str(out), "--budget",
            "2ep", "--topk", "1", "--per-family", "1", "--zoo", "2", "--evolve", "0",
            "--no-proxies", "--threads", "1", "--no-builtin-meta"]  # fmt: skip
    assert cli.main(argv) == 0
    pkg = next(out.glob("top1_*"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    res = subprocess.run(
        [sys.executable, "-m", "pytest", str(pkg / "tests"), "-q", "-p", "no:cacheprovider"],
        cwd=elsewhere, capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    assert "ModuleNotFoundError" not in res.stdout
    from dlnet import manifest

    assert manifest.problems(pkg) == []  # the package is still intact (tests/ is not sealed)


def test_bug_025_statusline_command_is_quoted_for_the_shell_of_the_platform(
    frozen_program, tmp_path, monkeypatch
):
    import shlex

    from dlnet.chat import usage

    cfg = tmp_path / "my cfg"  # a space: it must stay one word
    cmd = json.loads(usage.claude_statusline_settings(cfg))["statusLine"]["command"]
    assert shlex.split(cmd) == [
        "/opt/dlnet/dlnet",
        "run-script",
        str(cfg / "status" / "claude_statusline.py"),
    ]
    monkeypatch.setattr(os, "name", "nt")
    win = json.loads(usage.claude_statusline_settings(cfg))["statusLine"]["command"]
    assert win.startswith('/opt/dlnet/dlnet run-script "') and win.endswith('.py"')


def test_bug_023_setup_keeps_a_gpu_torch_that_works_unless_a_wheel_is_asked(monkeypatch, tmp_path):
    """2.15.0+cu132 on a driver that could run cu134 must not download several GB again."""
    from dlnet import envsetup

    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    calls = []
    good = {"version": "2.15.0+cu132", "cuda_build": "13.2", "hip_build": None, "available": True,
            "devices": ["RTX 3060"], "mps": False}  # fmt: skip
    old = {**good, "version": "2.14.1+cu130", "cuda_build": "13.0"}
    cpu = {**good, "version": "2.15.0+cpu", "cuda_build": None, "available": False, "devices": []}
    state = {"probe": good}

    def fake(cmd, timeout=30, env=None):
        calls.append(cmd)
        if cmd[0] == "nvidia-smi":
            if len(cmd) > 1:
                return 0, "0, NVIDIA GeForce RTX 3060, 12288, 620.85.02\n"
            return 0, "| NVIDIA-SMI 620.85  CUDA UMD Version: 13.5 |"
        if cmd[0] == "rocminfo":
            return 127, ""
        if "pip" in cmd:
            if "--dry-run" not in cmd:
                state["probe"] = good  # the install worked
            return 0, "ok"
        if "import json,torch" in cmd[2]:
            return 0, json.dumps(state["probe"])
        return 0, "1.0"

    monkeypatch.setattr(envsetup, "_run", fake)
    out = envsetup.setup(log=lambda m: None)
    assert "already uses this device" in out["skipped"] and not out["installed"]
    assert not any("pip" in c and "--dry-run" not in c for c in calls)
    state["probe"] = cpu  # a CPU torch is replaced
    assert envsetup.setup(check=False, log=lambda m: None)["installed"]
    state["probe"] = old  # a torch older than the row offers is replaced
    assert envsetup.setup(check=False, log=lambda m: None)["installed"]
    state["probe"] = good  # an explicit --wheel replaces it
    assert envsetup.setup(wheel="cu134", check=False, log=lambda m: None)["installed"]


def test_bug_028_env_setup_in_the_installed_program_builds_the_environment_and_hands_over(
    tmp_path, monkeypatch
):
    """`dlnet doctor` advised `dlnet env setup`, which always refused in the rpm/deb/exe
    ("the packaged program has no pip")."""
    import test_gpuenv as g

    from dlnet import __version__, doctor, envsetup, gpuenv, handover

    monkeypatch.setenv("DLNET_GPU_ENV", str(tmp_path / "gpu"))
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    wheel = tmp_path / "dlnet.whl"
    wheel.write_text("w")
    monkeypatch.setenv("DLNET_WHEEL", str(wheel))
    monkeypatch.delenv("DLNET_BUNDLED", raising=False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    m = g.FakeMachine(tmp_path)
    monkeypatch.setattr(envsetup, "_run", m)
    monkeypatch.setattr(gpuenv.shutil, "which", m.which)
    monkeypatch.setattr(gpuenv, "_free_gb", lambda d: 50.0)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/dlnet/dlnet")
    (advice,) = doctor.check_gpu_env()
    assert advice["status"] == "warn" and "dlnet env setup" in advice["fix"]
    out = envsetup.setup(log=lambda msg: None)  # used to raise EnvError("... has no pip ...")
    assert out["installed"] and (tmp_path / "gpu" / gpuenv.MARKER).exists()
    (ok,) = doctor.check_gpu_env()
    assert ok["status"] == "ok" and "torch 2.15.0+cu134" in ok["detail"]
    seen = []
    monkeypatch.setattr(handover.os, "execve", lambda path, argv, env: seen.append((path, argv)))
    handover.maybe(["design", "--data", "x.csv"])
    assert seen == [(str(tmp_path / "gpu/bin/python"),
                     [str(tmp_path / "gpu/bin/python"), "-P", "-m", "dlnet", "design", "--data", "x.csv"])]  # fmt: skip
    assert __version__ in (tmp_path / "gpu" / gpuenv.MARKER).read_text()


# ----------------------------------------------------------------------------- BUG-029


def _bug_029_train(pkg, *a, cwd):
    import subprocess

    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }  # bit for bit on the CPU needs one thread
    r = subprocess.run([sys.executable, str(pkg / "train.py"), *a], cwd=cwd, capture_output=True,
                       text=True, timeout=300, check=False, env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr[-1500:]
    return torch.load(pkg / "model.pt", map_location="cpu", weights_only=True)


def test_bug_029_exported_train_py_repeats_with_the_same_seed(tmp_path, tabular_csv):
    """The network was built before any seed was set: `train.py --seed 0` twice gave different
    weights (SSRN on Indian Pines, 60 epochs: test 0.4792 and 0.4974)."""
    out = tmp_path / "o"
    argv = ["design", "--data", str(tabular_csv), "--target", "y", "--out", str(out), "--budget",
            "2ep", "--topk", "1", "--per-family", "1", "--zoo", "2", "--evolve", "0",
            "--no-proxies", "--threads", "1", "--no-builtin-meta"]  # fmt: skip
    assert cli.main(argv) == 0
    pkg = next(out.glob("top1_*"))
    run = ["--data", str(tabular_csv), "--target", "y", "--epochs", "2"]
    first = _bug_029_train(pkg, *run, "--seed", "0", cwd=tmp_path)
    again = _bug_029_train(pkg, *run, "--seed", "0", cwd=tmp_path)
    other = _bug_029_train(pkg, *run, "--seed", "1", cwd=tmp_path)
    assert first.keys() == again.keys()
    assert all(torch.equal(first[k], again[k]) for k in first), "same seed, different weights"
    assert any(not torch.equal(first[k], other[k]) for k in first), "another seed, same weights"


def test_bug_029_train_py_makes_the_same_start_weights_as_the_search(tmp_path, tabular_csv):
    """The order is the one of search._new_trainer: seed, then build, then Trainer(seed): the weights
    of `train.py --seed S` start from the weights the search gave that seed."""
    import re as _re

    from dlnet import plugins
    from dlnet.zoo import families

    tpl = plugins.get_plugin("tabular").train_template
    assert tpl.index("torch.manual_seed(a.seed)") < tpl.index("model = build_model(")
    cfg = families.complete(
        {"family": "mlp", "width": 8, "depth": 1, "dropout": 0.0}, "tabular", (5,), 2
    )
    cfg.update(lr=1e-3, wd=1e-4, batch=32)
    X = np.random.default_rng(0).normal(size=(80, 5)).astype("float32")
    data = core.prepare(X, (X[:, 0] > 0).astype(int), "classification", seed=0)
    searched = search._new_trainer(cfg, data, 3, families.tabular_model).model.state_dict()
    torch.manual_seed(3)  # what the template does
    trained = families.tabular_model(cfg, 5, 2)
    assert all(torch.equal(searched[k], v) for k, v in trained.state_dict().items())
    assert _re.search(r"torch\.manual_seed\(a\.seed\)", tpl)


def test_bug_029_no_template_builds_a_model_before_it_sets_the_seed():
    from dlnet import gan_run, plugins, unfold_run

    checked = 0
    templates = {name: p.train_template for name, p in
                 ((n, plugins.get_plugin(n)) for n in plugins._registry()) if p.train_template}  # fmt: skip
    templates["gan"], templates["unfold"] = gan_run.TRAIN_PY, unfold_run.TRAIN_PY
    for name, tpl in templates.items():
        builds = [m.start() for m in re.finditer(r"\bbuild_model\(|\bU\.LISTA\(", tpl)]
        assert builds, name
        seeds = [m.start() for m in re.finditer(r"torch\.manual_seed\(a\.seed\)", tpl)]
        assert seeds and seeds[0] < builds[0], f"{name}: the model is built before the seed is set"
        assert "import torch" in tpl[: seeds[0]], name
        checked += 1
    assert checked >= 8  # tabular, arrays, hsi, hsi_sr, forecasting, anomaly, gan, unfold ...


def test_bug_029_a_trial_stopped_and_resumed_gives_the_same_final_weights(tmp_path, monkeypatch):
    """No test covered this: the checkpoint did not hold the batch generator or the dropout state, so
    a resumed run drew other batches than the run that was not stopped."""
    from dlnet.zoo import families

    X = np.random.default_rng(0).normal(size=(120, 5)).astype("float32")
    data = core.prepare(X, (X[:, 0] > 0).astype(int), "classification", seed=0)
    cfg = families.complete(
        {"family": "mlp", "width": 8, "depth": 2, "dropout": 0.3}, "tabular", (5,), 2
    )

    def run(folder, resume=False, stop_after=None):
        monkeypatch.setenv("DLNET_TRACK", str(folder))
        monkeypatch.setenv("DLNET_CKPT_EVERY", "1")
        monkeypatch.setenv("DLNET_RESUME", "1" if resume else "0")
        torch.manual_seed(5)
        model = families.tabular_model(cfg, 5, 2)
        if stop_after:
            real, calls = core.Trainer.fit, []

            def fit(self, *a, **k):
                if len(calls) == stop_after:
                    raise KeyboardInterrupt  # the process is stopped
                calls.append(1)
                return real(self, *a, **k)

            monkeypatch.setattr(core.Trainer, "fit", fit)
            with pytest.raises(KeyboardInterrupt):
                core.train_full(model, data, 3e-3, 1e-4, 32, 6, seed=5)
            monkeypatch.setattr(core.Trainer, "fit", real)
            return None
        tr, _ = core.train_full(model, data, 3e-3, 1e-4, 32, 6, seed=5)
        return model.state_dict(), [h["train_loss"] for h in tr.history]

    whole, whole_loss = run(tmp_path / "whole")
    run(tmp_path / "cut", stop_after=3)
    resumed, resumed_loss = run(tmp_path / "cut", resume=True)
    # the best-validation weights can come from before the stop: the losses of the epochs after it
    # (other batches, other dropout masks if the random state is not restored) tell the truth
    assert whole_loss == resumed_loss
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)


# ----------------------------------------------------------------------------- BUG-030


@pytest.mark.regression
def test_bug_030_a_repository_without_a_commit_has_a_branch_and_can_take_the_first_commit(tmp_path):
    import subprocess

    from dlnet.gitops import repo

    subprocess.run(["git", "init", "-q", "-b", "trunk", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    assert repo.current_branch(tmp_path) == "trunk"  # `rev-parse --abbrev-ref HEAD` fails here
    st = repo.status(tmp_path)
    assert st["branch"] == "trunk" and st["detached"] is False
    ident = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org",
    }  # fmt: skip
    for k, v in ident.items():
        os.environ[k] = v
    try:
        subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "first"], check=True)
    finally:
        for k in ident:
            os.environ.pop(k, None)
    assert repo.current_branch(tmp_path) == "trunk"
    subprocess.run(["git", "-C", str(tmp_path), "checkout", "-q", "--detach"], check=True)
    assert repo.current_branch(tmp_path) == "HEAD"


@pytest.mark.regression
def test_bug_029_a_checkpoint_of_an_older_version_without_rng_still_resumes(tmp_path, monkeypatch):
    from dlnet.zoo import families

    X = np.random.default_rng(0).normal(size=(120, 5)).astype("float32")
    data = core.prepare(X, (X[:, 0] > 0).astype(int), "classification", seed=0)
    cfg = families.complete(
        {"family": "mlp", "width": 8, "depth": 2, "dropout": 0.3}, "tabular", (5,), 2
    )
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    monkeypatch.setenv("DLNET_CKPT_EVERY", "1")
    monkeypatch.setenv("DLNET_RESUME", "0")
    real, calls = core.Trainer.fit, []

    def fit(self, *a, **k):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(core.Trainer, "fit", fit)
    with pytest.raises(KeyboardInterrupt):
        core.train_full(families.tabular_model(cfg, 5, 2), data, 3e-3, 1e-4, 32, 4, seed=1)
    monkeypatch.setattr(core.Trainer, "fit", real)
    ck = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=True)
    ck.pop("rng")  # what 2.10.0 wrote
    torch.save(ck, tmp_path / "last.pt")
    monkeypatch.setenv("DLNET_RESUME", "1")
    tr, _ = core.train_full(families.tabular_model(cfg, 5, 2), data, 3e-3, 1e-4, 32, 4, seed=1)
    assert len(tr.history) == 4


@pytest.mark.regression
@pytest.mark.parametrize(
    ("latest", "status", "kind", "newer", "command"),
    [
        ("9.9.9", "newer", "rpm", True, "dlnet update --yes"),
        ("9.9.9", "newer", "pip", True, "dlnet update"),  # pip owns it: DLNet prints the command
        ("0.0.1", "ahead", "rpm", False, ""),
    ],
)
def test_bug_031_dashboard_update_check_reads_what_the_cli_prints(
    monkeypatch, capsys, tmp_path, latest, status, kind, newer, command
):
    """The answer of the REAL `dlnet update --check --json` (indented JSON, exit code 1 when an
    update exists), not a made-up one, goes through the dashboard's reader."""
    from dlnet import cli, selfmanage, ui_app

    inst = selfmanage._make(kind, "/opt/dlnet", "test")
    monkeypatch.setattr(selfmanage, "detect_install", lambda via=None: inst)
    monkeypatch.setattr(selfmanage, "latest_release", lambda k: {"version": latest, "assets": {}})

    def run(argv):
        code = cli.main(argv[argv.index("update") :])
        return code, capsys.readouterr().out

    app = ui_app.App.__new__(ui_app.App)
    code, out = run(["update", "--check", "--json"])
    assert code == (1 if newer else 0) and json.loads(out)["status"] == status
    r = app.update_check(run)
    assert r == {"available": True, "current": selfmanage.current_version(kind), "latest": latest,
                 "kind": kind, "newer": newer, "command": command}  # fmt: skip


@pytest.mark.regression
def test_bug_031_a_failed_update_check_says_why():
    from dlnet import ui_app

    app = ui_app.App.__new__(ui_app.App)
    argv = [sys.executable, "-c", "import sys; print('dlnet update: no network', file=sys.stderr); sys.exit(2)"]  # fmt: skip
    r = app.update_check(lambda _: ui_app._run_update_check(argv))
    assert r == {"available": False, "message": "dlnet update: no network"}


@pytest.mark.regression
def test_v2_14_defaults_are_unchanged_dse_is_off_and_the_search_is_the_same(tmp_path, request):
    """v2.14.0 acceptance: the default search changes only if the stored comparison favours it
    (examples/search_scale/results.md). With no --dse the options, the signatures, the files and
    the ranking are those of v2.13: no search_report.json, no predictor, no motif library."""
    import inspect

    import numpy as np
    import pandas as pd
    import torch

    from dlnet import cli, search

    threads = torch.get_num_threads()  # a design run pins one thread; give it back at the end
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    args = cli.build_parser().parse_args(["design", "--data", "x.csv"])
    assert args.dse == ""
    assert inspect.signature(search.run_search).parameters["promote"].default is None
    for name in ("order", "observe"):
        assert inspect.signature(search.run_hyperband).parameters[name].default is None
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    csv = tmp_path / "d.csv"
    pd.DataFrame({**{f"x{i}": X[:, i] for i in range(4)}, "y": (X[:, 0] > 0).astype(int)}).to_csv(
        csv, index=False
    )
    base = ["design", "--data", str(csv), "--target", "y", "--budget", "80ep", "--topk", "2",
            "--zoo", "6", "--per-family", "1", "--evolve", "0", "--seed", "2"]  # fmt: skip
    boards = []
    for k, extra in enumerate(([], ["--dse", "off"])):
        out = tmp_path / f"o{k}"
        assert cli.main([*base, *extra, "--out", str(out)]) == 0
        assert not (out / "search_report.json").exists()
        boards.append(json.loads((out / "leaderboard.json").read_text()))
    key = lambda b: [(t["name"], t["val_mean"]) for t in b["top_k"]]
    assert key(boards[0]) == key(boards[1])
    assert "dse" not in boards[0] and "library" in boards[0]["search_coverage"]


@pytest.mark.parametrize("op, dims, kind, attr", [
    ("vae_bottleneck", (4, 6, 6), "map", "last_kl"), ("moe_ffn", (6, 8), "seq", "aux_loss")])  # fmt: skip
def test_a_network_that_stores_a_loss_can_be_copied_after_a_training_step(op, dims, kind, attr):
    """The stored KL or balancing loss is a tensor of the autograd graph: copy.deepcopy (EMA, the gradient-noise
    estimate) and torch.save of the network refused it after a training forward."""
    import copy
    import io

    from dlnet.zoo.core import OPS

    net = OPS[op].build(dims, kind, **OPS[op].defaults).train()
    x = torch.randn(3, *dims)
    net(x).sum().backward()
    twin = copy.deepcopy(net)
    assert getattr(net, attr) is not None and getattr(twin, attr) is None
    torch.save(net, io.BytesIO())
    assert torch.equal(net.eval()(x), twin.eval()(x))


@pytest.mark.regression
@pytest.mark.parametrize("task", ["multilabel", "regression", "classification"])
def test_bug_032_an_ensemble_trains_on_several_targets(task):
    """TabM gives (B, k, out) in training: with a two-column target (multi-output regression,
    multilabel) `members` did not see the ensemble, so every TabM network raised and was dropped."""
    from dlnet.zoo import families

    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 5)).astype("float32")
    raw = np.stack([X[:, 0] + X[:, 1], X[:, 2] - X[:, 0], X[:, 3]], 1)
    y = {"multilabel": (raw > 0).astype(int), "regression": raw, "classification": (raw[:, 0] > 0).astype(int)}[task]  # fmt: skip
    data = core.prepare(X, y, task, seed=0)
    for fam in ("tabm", "tabm_plr", "tabm_mini", "tabm_packed"):
        cfg = families.complete(
            {"family": fam, "width": 32, "depth": 1, "dropout": 0.0},
            "tabular",
            (5,),
            data["out_dim"],
        )
        torch.manual_seed(0)
        tr = core.Trainer(families.tabular_model(cfg, 5, data["out_dim"]), data, lr=1e-2, batch=32)
        xb, yb = torch.as_tensor(data["Xtr"][:8]), torch.as_tensor(data["ytr"][:8])
        out, target = core.members(tr.model.train(), tr.model.train()(xb), yb)
        k = tr.model.ensemble_k
        assert k > 1 and len(out) == len(target) == 8 * k and torch.equal(target[:k], yb[:1].expand(k, *yb.shape[1:]))  # fmt: skip
        tr.fit(1)
        first = tr.last_train_loss
        tr.fit(14)
        assert tr.last_train_loss < first, fam
        tr.evaluate("va")


def _bug_033_project(tmp_path, monkeypatch):
    """A new project as the user guide makes it: a baseline on main, trained with its own script."""
    import subprocess

    from dlnet.project import template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    root = Path(template.create_project("lab", tmp_path, git=True)["path"])

    def sh(*cmd, cwd=root):
        # what `pip install -e .` in the project folder does: the MAIN checkout is on the path
        env = {
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False, env=env)
        assert res.returncode == 0, res.stdout + res.stderr
        return res.stdout

    sh("git", "checkout", "-q", "main")
    return root, sh


@pytest.mark.regression
def test_bug_033_the_script_of_a_project_trains_the_seeds_the_merge_gate_needs(
    tmp_path, monkeypatch
):
    """`scripts/train.py E001` made one run and had no --seed, but `dlnet exp validate` needs three
    seeds on both sides: with the project's own script no experiment could ever be merged."""
    from dlnet.exp import gate, lifecycle
    from dlnet.project import experiments

    root, sh = _bug_033_project(tmp_path, monkeypatch)
    base = root / "configs/base.yaml"  # real data, as every project has them in the end
    base.write_text(base.read_text().replace("source: synthetic", "source: file"))
    y = np.random.RandomState(0).randint(0, 3, 600)
    X = np.random.RandomState(1).normal(size=(600, 8)) + y[:, None]
    np.savez(root / "data/dataset.npz", X=X.astype("float32"), y=y.astype("int64"))
    sh(sys.executable, "-m", "lab.lib.manifest", "update")
    exp = experiments.new_experiment(root, "baseline")
    (root / exp["config"]).write_text("id: E001\nhypothesis: baseline\ntrain:\n  lr: 0.00001\n  epochs: 2\n")  # fmt: skip
    sh("git", "add", "-A"), sh("git", "commit", "-qm", "E001")
    out = sh(sys.executable, "scripts/train.py", "E001")
    assert "(3 seeds)" in out and " +- " in out
    sh("git", "commit", "-qam", "log")
    first = json.loads((root / "runs/E001/seed-1/run.json").read_text())["metrics"]
    sh(sys.executable, "scripts/train.py", "E001", "--seeds", "1", "--device", "cpu")
    assert json.loads((root / "runs/E001/seed-1/run.json").read_text())["metrics"] == first
    sh("git", "checkout", "-q", "experiments/LOG.md")

    wt = Path(lifecycle.start(root, "a learning rate that learns")["abs_path"])
    cfg = wt / "configs/exp/E002.yaml"
    cfg.write_text(cfg.read_text() + "\ntrain:\n  lr: 0.01\n  epochs: 2\n")
    sh("git", "commit", "-qam", "lr", cwd=wt)
    sh(sys.executable, "scripts/train.py", "E002", cwd=wt)
    sh("git", "commit", "-qam", "log", cwd=wt)
    rep = gate.validate(root, "E002")
    assert rep["ok"], rep["message"]
    assert rep["verdict"]["verdict"] == "better" and rep["verdict"]["n"] == 3


@pytest.mark.regression
def test_bug_034_an_experiment_worktree_trains_its_own_code(tmp_path, monkeypatch):
    """An editable install points at the main checkout, so `scripts/train.py` in an experiment
    worktree trained main's code and recorded the experiment's commit."""
    from dlnet.exp import lifecycle

    root, sh = _bug_033_project(tmp_path, monkeypatch)
    wt = Path(lifecycle.start(root, "other code")["abs_path"])
    src = wt / "src/lab/training.py"
    src.write_text(
        src.read_text().replace('metrics={"val_acc": val_acc}', 'metrics={"val_acc": 0.123}')
    )
    sh("git", "commit", "-qam", "code", cwd=wt)
    sh(sys.executable, "scripts/train.py", "E001", "--seeds", "1", cwd=wt)
    assert json.loads((wt / "runs/E001/seed-1/run.json").read_text())["metrics"] == {
        "val_acc": 0.123
    }
    # any other way to start it that would run main's code is refused, with what to do
    code = f"from lab.training import train; train({str(wt)!r}, 'E001')"
    with pytest.raises(AssertionError, match="not from .*scripts/train.py"):
        sh(sys.executable, "-c", code)
    sh(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "tests/test_models.py",
        cwd=wt,
    )


# ---------------------------------------------------------------- BUG-035..038: a real agent in 2.11


@pytest.mark.regression
def test_bug_035_a_chat_agent_can_commit_and_train_its_experiment(tmp_path, monkeypatch):
    """Below the permission `full` an agent of `dlnet chat --exp` has no shell, and no DLNet tool
    committed or trained: the line `exp start` prints led to an agent that could only talk."""
    from dlnet import mcp_schema
    from dlnet.chat import permissions
    from dlnet.exp import lifecycle, work

    root, _ = _bug_033_project(tmp_path, monkeypatch)
    wt = Path(lifecycle.start(root, "a learning rate that learns")["abs_path"])
    cfg = wt / "configs/exp/E001.yaml"
    cfg.write_text(cfg.read_text() + "\ntrain:\n  epochs: 1\n")
    work.commit(root, "E001", "one epoch")
    out = work.train(root, "E001", device="cpu")
    assert out["ok"] and [r["seed"] for r in out["runs"]] == [1, 2, 3]
    assert not any(r["dirty"] for r in out["runs"])
    tool = next(t for t in mcp_schema.TOOLS if t["name"] == "dlnet_experiment")
    assert {"commit", "train"} <= set(tool["inputSchema"]["properties"]["action"]["enum"])
    assert "dlnet_experiment" in permissions.tools_for("accept_edits")


@pytest.mark.regression
def test_bug_036_dlnets_own_folders_do_not_dirty_a_git_project(tmp_path):
    """`dlnet chat` in a project left `chats/` untracked there, so main was "dirty" and the merge
    gate refused every experiment."""
    import subprocess

    from dlnet import service
    from dlnet.chat.store import ChatStore

    sh = lambda *a: subprocess.run(a, cwd=tmp_path, capture_output=True, text=True, check=True)
    sh("git", "init", "-q")
    service.Workspace(tmp_path)
    (tmp_path / "jobs" / "x.log").write_text("log")
    ChatStore(tmp_path).create(provider="claude")
    assert sh("git", "status", "--short", "-uall").stdout == ""
    # a folder that was there before is the user's: nothing is hidden in it
    other = tmp_path / "other"
    (other / "jobs").mkdir(parents=True)
    service.Workspace(other)
    assert not (other / "jobs" / ".gitignore").exists()


@pytest.mark.regression
def test_bug_037_an_agent_waiting_in_the_worktree_does_not_block_its_own_gate(
    tmp_path, monkeypatch
):
    """The agent that asks over HTTP (or a person on the dashboard while the agent's window is
    open) got "something runs in the worktree (process pid N)": the agent itself. `update` even
    refused the session that called it."""
    import subprocess

    from exp_gate_fixtures import make_exp, make_project

    from dlnet import exp

    root = make_project(tmp_path)
    exp_id, wt = make_exp(root)
    # the guard of conftest.py never starts a program named `claude`: another one that only sits
    # there (test_exp_work.py::test_programs_that_only_sit_in_the_folder has the names)
    fake = tmp_path / "nvim"
    fake.symlink_to(sys.executable)
    agent = subprocess.Popen([str(fake), "-c", "import time; time.sleep(60)"], cwd=wt)
    try:
        assert exp.validate(root, exp_id)["ok"]
        exp.claim_agent(root, exp_id, session="mine")  # this process: `dlnet chat --exp`
        assert exp.update(root, exp_id)["ok"]
    finally:
        agent.kill()
        agent.wait()


@pytest.mark.regression
def test_bug_038_a_refusal_names_the_file_and_the_program(tmp_path):
    """The gate said "process pid 147401" and "main has uncommitted changes", `dlnet project check`
    "FAILED (1 errors)": nothing to act on."""
    import subprocess

    from exp_gate_fixtures import git, make_exp, make_project

    from dlnet import exp

    root = make_project(tmp_path)
    git(root, "checkout", "-q", "main")
    exp_id, wt = make_exp(root)
    (root / "a.txt").write_text("edited on main")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=wt)
    try:
        message = exp.validate(root, exp_id)["steps"][0]["message"]
    finally:
        proc.kill()
        proc.wait()
    assert "(a.txt)" in message and f"pid {proc.pid}: " in message and "time.sleep" in message


@pytest.mark.regression
def test_bug_039_every_dashboard_shows_the_request_of_an_agent(tmp_path, monkeypatch):
    """`dlnet chat` works in the current folder, `dlnet ui` in `./dlnet-workspace`: the request of
    an agent was written into the workspace of the one and looked up in the other, so the Allow
    button never appeared and no agent could merge."""
    from exp_gate_fixtures import make_exp, make_project

    from dlnet import exp_service, mcp_tools, service, ui_routes
    from dlnet.gitops import project

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "home" / "projects.json"))
    root = make_project(tmp_path)
    project.open_project(root)
    exp_id, _ = make_exp(root)
    call = {"action": "merge", "id": exp_id, "wait": 120}
    chat = mcp_tools.Service(root)  # the chat's workspace is the project folder
    try:
        with pytest.raises(service.ServiceError, match=f"dlnet exp merge {exp_id}"):
            chat.call("dlnet_experiment", call, caller="accept_edits")
        get = ui_routes._PROJECT_GET["/api/projects/exp"]  # a dashboard with its own workspace
        (item,) = get(None, {"path": str(root)}, {})["approvals"]
        allow = ui_routes._PROJECT_POST["/api/projects/exp/approval"]
        allow(None, {}, {"id": item["id"], "allow": True})
        out = chat.call("dlnet_experiment", call, caller="accept_edits")
        assert out["status"] == "succeeded" and out["report"]["merged"]
        assert exp_service.pending(root) == []
    finally:
        chat.close()


@pytest.mark.regression
def test_bug_040_cv_squared_is_the_population_variance_of_the_reference_code():
    """`moe_ffn` (shazeer routing) took the squared coefficient of variation with the unbiased
    variance (divided by N - 1); the reference of Shazeer et al. (tensor2tensor `cv_squared`)
    divides by N, so the importance and load losses were (N / (N - 1)) times too large (14% with 8
    experts). The expected numbers are the reference formula written out: sum((x - mean)^2) / N
    over (mean^2 + 1e-10)."""
    from dlnet.zoo import ops_hsicls as hc

    def reference(x):  # tensor2tensor/utils/expert_utils.py cv_squared, in plain python
        n = len(x)
        mean = sum(x) / n
        return (sum((v - mean) ** 2 for v in x) / n) / (mean**2 + 1e-10)

    for x in ([1.0, 3.0], [0.0, 2.0, 4.0, 6.0], [5.0, 1.0, 1.0, 1.0, 2.0, 0.5, 0.5, 3.0]):
        assert hc.cv_squared(torch.tensor(x)).item() == pytest.approx(reference(x), rel=1e-5)
    assert hc.cv_squared(torch.tensor([1.0, 3.0])).item() == pytest.approx(0.25, rel=1e-6)


@pytest.mark.regression
def test_bug_041_gcn_adds_its_bias_after_the_propagation():
    """`gcn` computed A_hat (H W + b): the bias went through the propagation, so node i got
    b * (row sum of A_hat) and nodes of different degree got different biases. Kipf and Welling
    (eq. 2, no bias) and the reference code (the bias is added after the product, as in PyG's
    GCNConv) compute A_hat H W + b."""
    from dlnet.zoo import core

    n, f, o = 6, 3, 4
    layer = core.OPS["gcn"].build((n, f + n), "graph", out=o, act="identity").eval()
    with torch.no_grad():
        layer.lin.bias.copy_(torch.tensor([0.5, -1.0, 2.0, 0.25]))
    a = torch.zeros(n, n)
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (1, 4), (4, 5)):  # nodes of degree 1, 3 and 2
        a[i, j] = a[j, i] = 1.0
    h = torch.randn(1, n, f)
    got = layer(torch.cat([h, a.expand(1, n, n)], -1))[0, :, :o]
    hat = a + torch.eye(n)
    d = hat.sum(-1).pow(-0.5)
    hat = d[:, None] * hat * d[None, :]
    expected = hat @ (h[0] @ layer.lin.weight.t()) + layer.lin.bias
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------- BUG-042, 043: a real MLflow server in 2.12


def _bug_042_env(monkeypatch, server):
    from dlnet import mlflow_log

    for name in [k for k in os.environ if k.startswith(("MLFLOW_", "DLNET_EXP"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", server.url)
    mlflow_log._TRACKERS.clear()


@pytest.mark.regression
def test_bug_042_a_training_run_is_recorded_on_a_server_that_checks_names(
    tmp_path, monkeypatch, fake_mlflow
):
    """An exported package writes `config.yaml` as JSON text; the parameters were read line by line as
    YAML, so their names kept the quotes (`"lr"`). A real MLflow server refuses such a name with HTTP
    400: every training run stayed RUNNING with no parameter, no metric and no score. The fake server
    of the tests took any name, so nothing was red."""
    from dlnet import mlflow_log

    _bug_042_env(monkeypatch, fake_mlflow)
    (tmp_path / "config.yaml").write_text(
        json.dumps(
            {"plugin": "tabular", "cfg": {"lr": 0.01, "widths": [8, 8], "ok": True}}, indent=2
        )
    )
    t = mlflow_log.tracker(tmp_path, package=tmp_path)
    t.row({"epoch": 1, "train_loss": 1.0, "val": 0.5})
    t.row({"final": True, "val": {"score": 0.5}, "test": {"acc@1": 0.4}})
    (run,) = fake_mlflow.runs.values()
    assert run["status"] == "FINISHED"
    assert run["params"] == {"plugin": "tabular", "cfg.lr": "0.01", "cfg.ok": "true"}
    assert fake_mlflow.metric("run001", "val") == [(1, 0.5)]
    assert fake_mlflow.metric("run001", "test_acc_1") == [(1, 0.4)]


@pytest.mark.regression
def test_bug_042_refused_parameters_do_not_cost_the_metrics(
    tmp_path, monkeypatch, fake_mlflow, capsys
):
    """The run id was saved only after the parameters were accepted: a refused batch switched the
    tracking off and left an empty run that `dlnet mlflow sync` did not know, so it made a second."""
    from dlnet import mlflow_log

    _bug_042_env(monkeypatch, fake_mlflow)
    monkeypatch.setattr(mlflow_log, "config_params", lambda path: {'"lr"': "0.01"})
    (tmp_path / "metrics.jsonl").write_text('{"epoch": 1, "val": 0.5}\n{"epoch": 2, "val": 0.6}\n')
    t = mlflow_log.tracker(tmp_path, package=tmp_path)
    t.row({"epoch": 1, "val": 0.5})
    assert fake_mlflow.metric("run001", "val") == [(1, 0.5)]
    said = capsys.readouterr().err
    assert "Names may only contain" in said and said.count("warning") == 1  # the server's own words
    from dlnet import mlflow_cli

    got = mlflow_cli.sync_folder(mlflow_log.settings(), tmp_path, "pkg")
    assert got["run_id"] == "run001" and list(fake_mlflow.runs) == ["run001"]
    assert fake_mlflow.metric("run001", "val") == [(1, 0.5), (2, 0.6)]


@pytest.mark.regression
def test_bug_043_an_experiment_is_recorded_on_mlflow_and_linked_in_its_log_and_merge(
    tmp_path, monkeypatch, fake_mlflow
):
    """The training script of a research project never talked to MLflow: the `mlflow` column of the log
    and the link of the merge message were always `-`, whatever `dlnet mlflow set` said."""
    from dlnet import mlflow_cli
    from dlnet.exp import gate, lifecycle, work
    from dlnet.project import explog

    root, _sh = _bug_033_project(tmp_path, monkeypatch)
    _bug_042_env(monkeypatch, fake_mlflow)
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    mlflow_cli.configure(tmp_path / "ws", {"uri": fake_mlflow.url, "experiment": "phd"})
    monkeypatch.setattr(work.gate, "project_python", lambda *a: ([sys.executable], "test"))
    wt = Path(lifecycle.start(root, "a wider net")["abs_path"])
    cfg = wt / "configs/exp/E001.yaml"
    cfg.write_text(cfg.read_text() + "\nseeds: [1, 2]\ntrain:\n  epochs: 2\n")
    work.commit(root, "E001", "config")
    assert work.train(root, "E001")["ok"]
    assert list(fake_mlflow.experiments) == ["lab/E001"]
    assert [r["name"] for r in fake_mlflow.runs.values()] == ["E001-seed-1", "E001-seed-2"]
    for rid, run in fake_mlflow.runs.items():
        assert run["status"] == "FINISHED" and run["params"]["train.epochs"] == "2"
        assert [s for s, _ in fake_mlflow.metric(rid, "val_acc")] == [1, 2]
        assert run["tags"]["dlnet.exp"] == "E001" and run["tags"]["dlnet.commit"]
        assert run["tags"]["dlnet.branch"].startswith("dlnet/exp/E001-")
    link = f"{fake_mlflow.url}/#/experiments/1"
    assert explog.read_rows(wt / "experiments/LOG.md")[0]["mlflow"] == link
    info = json.loads((wt / "runs/E001/seed-2/run.json").read_text())
    assert info["mlflow"] == f"{link}/runs/run002"
    work.commit(root, "E001", "result")
    row = explog.read_rows(wt / "experiments/LOG.md")[0]
    part = {"v": None, "baseline": None, "metric": "val_acc", "code_notes": []}
    subject = gate._message({"id": "E001", "hypothesis": "wider"}, part, 1, gate.Options(), row)
    assert subject.splitlines()[0].endswith(f"| mlflow:{link}")


@pytest.mark.regression
def test_bug_044_a_cancelled_run_that_is_resumed_ends_as_finished_on_mlflow(
    tmp_path, monkeypatch, fake_mlflow
):
    """`dlnet mlflow sync` closes the run of a cancelled trial as KILLED. When the trial was resumed
    afterwards its last scores were never sent and the run stayed KILLED: a closed run was final."""
    from dlnet import mlflow_log

    _bug_042_env(monkeypatch, fake_mlflow)

    def tracker():  # each one is a new process
        return mlflow_log.Tracker(tmp_path, mlflow_log.settings(), True, tmp_path)

    t = tracker()
    t.end("KILLED")  # nothing was recorded yet: nothing to close
    assert not fake_mlflow.runs
    t.row({"epoch": 1, "val": 0.1})
    t.end("KILLED")
    t.end("FAILED")  # it is closed already
    assert fake_mlflow.runs["run001"]["status"] == "KILLED"
    t = tracker()
    t.row({"epoch": 2, "val": 0.2})
    assert t.state["finished"] is False
    t.end("KILLED")  # cancelled again, after its last epoch
    t = tracker()
    t.final({"final": True, "val": {"score": 0.5}})
    assert fake_mlflow.runs["run001"]["status"] == "FINISHED" and list(fake_mlflow.runs) == [
        "run001"
    ]
    assert fake_mlflow.metric("run001", "val_score") == [(2, 0.5)]


def test_bug_045_walk_and_mutate_accept_every_op_of_the_registry():
    """`moe_ffn` (v2.12.0) has the integer parameter `experts`; `space.children` read it as the
    list of experts of the `moe` combinator and `walk` died with "argument of type 'int' is not
    iterable" on any spec that held one, so a search that sampled it stopped at the first mutation.
    No op may have a parameter that the walk takes for a sub-network."""
    from dlnet.zoo import OPS, space

    rng = np.random.default_rng(0)
    for name, op in OPS.items():
        leaf = {"op": name, **{k: v[-1] for k, v in op.space.items()}}
        assert [n["op"] for _, n in space.walk({"op": "seq", "body": [leaf]})] == ["seq", name]
    spec = {"op": "seq", "body": [{"op": "moe_ffn", "experts": 4, "k": 2}, {"op": "glu"}]}
    assert space.mutate(spec, "seq", (6, 8), rng) is not None
    moe = {"op": "moe", "experts": {"n": 2, "body": {"op": "glu"}}}
    assert [n["op"] for _, n in space.walk(moe)] == ["moe", "glu"]


@pytest.mark.regression
def test_bug_046_mlflow_set_takes_the_address_as_it_is_typed(tmp_path, fake_mlflow, capsys):
    """`dlnet mlflow set http://host:5000` ignored the address, because only `--uri` was read, and
    ended with a Python traceback that says the address must start with http://."""
    from dlnet import cli, mlflow_cli
    from dlnet.cli_util import CliError

    ws = ["--workspace", str(tmp_path)]
    assert cli.main(["mlflow", "set", fake_mlflow.url, *ws]) == 0
    assert mlflow_cli.load(tmp_path)["uri"] == fake_mlflow.url
    assert cli.main(["mlflow", "set", fake_mlflow.url, "--uri", fake_mlflow.url, *ws]) == 0
    capsys.readouterr()
    for bad, said in (
        (["http://a:5000", "--uri", "http://b:5000"], "one server address"),
        (["http://a:5000", "http://b:5000"], "one server address"),
        (["minipc:5000"], "must start with http"),
    ):
        with pytest.raises(CliError) as e:
            cli.main(["mlflow", "set", *bad, *ws])
        assert (e.value.code, e.value.error_id) == (2, "E-OPTION-VALUE")
        err = capsys.readouterr().err
        assert said in err and "Traceback" not in err
    assert mlflow_cli.load(tmp_path)["uri"] == fake_mlflow.url  # a refused address changes nothing


@pytest.mark.regression
def test_bug_046_a_service_error_is_one_line_on_the_command_line(monkeypatch, capsys):
    """Any problem of the shared service layer that no command turned into a message of its own
    was a traceback; other ValueErrors are bugs and keep theirs."""
    from dlnet import cli, service
    from dlnet.cli_util import CliError

    def fails(error):
        def run(argv=None):
            raise error

        return run

    monkeypatch.setattr(cli, "_main", fails(service.ServiceError("no such job")))
    with pytest.raises(CliError) as e:
        cli.main(["jobs"])
    assert (e.value.code, e.value.error_id) == (2, None)
    assert capsys.readouterr().err == "dlnet: error: no such job\n"
    monkeypatch.setattr(cli, "_main", fails(ValueError("a bug")))
    with pytest.raises(ValueError, match="a bug") as e:
        cli.main(["jobs"])
    assert not isinstance(e.value, CliError)


@pytest.mark.regression
def test_bug_047_exp_train_passes_the_seeds_as_the_project_script_reads_them(tmp_path, monkeypatch):
    """`dlnet exp train E001 --seeds 1,2` (and `seeds` of the MCP tool `dlnet_experiment`) handed
    `1,2` in one piece to `scripts/train.py`, which reads whole numbers: no training could start with
    seeds of its own. Here the script is the real one of `dlnet project new`."""
    from dlnet.exp import lifecycle, work

    root, _sh = _bug_033_project(tmp_path, monkeypatch)
    monkeypatch.setattr(work.gate, "project_python", lambda *a: ([sys.executable], "test"))
    wt = Path(lifecycle.start(root, "a wider net")["abs_path"])
    cfg = wt / "configs/exp/E001.yaml"
    cfg.write_text(cfg.read_text() + "\ntrain:\n  epochs: 1\n")
    work.commit(root, "E001", "config")
    out = work.train(root, "E001", seeds="4, 5", device="cpu")
    assert out["ok"], out["next"]
    assert sorted(r["seed"] for r in out["runs"]) == [4, 5]


@pytest.mark.regression
def test_bug_048_a_generation_that_fails_does_not_end_the_design(tmp_path, monkeypatch):
    """When every child of an evolution generation failed to train, the whole design ended with
    "every candidate failed to train" and exit code 4, although the search before it had trained
    and ranked its candidates."""
    from dlnet import cli, search
    from dlnet.cli_util import CliError

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    rows = np.column_stack([x, (x[:, 0] * x[:, 1] > 0).astype(int)])
    csv = tmp_path / "d.csv"
    np.savetxt(csv, rows, delimiter=",", header="a,b,c,d,e,f,y", comments="", fmt="%.5f")
    real, calls = search.run_search, []

    def run_search(data, cands, *a, **k):
        calls.append(len(cands))
        if len(calls) == 1:
            return real(data, cands, *a, **k)

        def broken(*_):
            raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

        return real(data, cands, a[0], a[1], broken, *a[3:], **k)

    monkeypatch.setattr(search, "run_search", run_search)
    base = ["design", "--data", str(csv), "--target", "y", "--budget", "120ep", "--topk", "1",
            "--zoo", "6", "--per-family", "1", "--evolve-pop", "2", "--no-proxies", "--seed", "1"]  # fmt: skip
    out = tmp_path / "out"
    assert cli.main([*base, "--evolve", "1", "--out", str(out)]) == 0
    assert len(calls) == 2
    board = json.loads((out / "leaderboard.json").read_text())
    assert board["top_k"] and board["module_zoo"]["evolution"][0]["best_rung1_val"] is None
    assert len([f for f in board["failed_candidates"] if "mat1 and mat2" in f["error"]]) == calls[1]

    def refuses(*a, **k):  # any other error still ends the design
        raise CliError("no", 4, error_id="E-NO-CANDIDATE-LIMITS") if calls else None

    calls.clear()
    monkeypatch.setattr(
        search, "run_search",
        lambda data, cands, *a, **k: refuses() if calls else (calls.append(1), real(data, cands, *a, **k))[1],
    )  # fmt: skip
    with pytest.raises(CliError, match="no"):
        cli.main([*base, "--evolve", "1", "--out", str(tmp_path / "out2")])


def test_bug_049_the_search_reports_its_progress_while_it_runs(tmp_path):
    """With the log in a file (nohup, systemd, a cluster job) the `[search]` lines went to a
    buffered stdout: they were written after `[done]`, and the first rung of a long search said
    nothing until it ended. A 2 h design looked dead for 46 minutes."""
    import subprocess

    rng = np.random.default_rng(0)
    x = rng.normal(size=(160, 5))
    rows = np.column_stack([x, (x[:, 0] > 0).astype(int)])
    csv = tmp_path / "d.csv"
    np.savetxt(csv, rows, delimiter=",", header="a,b,c,d,e,y", comments="", fmt="%.5f")
    log = tmp_path / "design.log"
    with log.open("w") as f:
        rc = subprocess.run(
            [sys.executable, "-m", "dlnet", "design", "--data", str(csv), "--target", "y",
             "--budget", "60ep", "--topk", "1", "--zoo", "2", "--per-family", "1", "--evolve", "0",
             "--no-proxies", "--hparams", "off", "--out", str(tmp_path / "out")],
            stdout=f, stderr=subprocess.STDOUT, check=False, timeout=600,
            env={k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"},
        ).returncode  # fmt: skip
    text = log.read_text()
    assert rc == 0, text[-2000:]
    assert 0 < text.index("[search] rung 1") < text.index("[done]")


def test_bug_049_a_long_rung_says_how_far_it_is(monkeypatch):
    from dlnet import clock, search

    t = [0.0]
    monkeypatch.setattr(clock.time, "monotonic", lambda: t[0])
    lines: list[str] = []
    beat = search.Heartbeat(lines.append, "[search] rung 1 (4 ep)", 3)
    beat.tick(0.5)  # right after the start: quiet
    t[0] = 61
    beat.tick(0.75)
    t[0] = 100
    beat.tick(0.9)  # less than a minute after the last line
    assert lines == ["[search] rung 1 (4 ep): 2/3 trained; best val=0.7500"]


def test_bug_050_leafgit_started_as_a_module_is_leafgit(monkeypatch):
    """`dlnet doctor` said "port 8765 is held by leafgit.cli, not LeafGit; stop that program" when
    LeafGit's launcher runs `python3 -P -m leafgit.cli ui`."""
    from dlnet import doctor, ports, selfmanage

    monkeypatch.setattr(ports, "in_use", lambda p: True)
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 7)
    monkeypatch.setattr(
        selfmanage, "cmdline", lambda pid: "/usr/bin/python3 -P -m leafgit.cli ui --port 8765"
    )
    assert ports.held_by(8765, "leafgit") and not ports.held_by(8765, "dlnet")
    assert ports.holder(8765) == "leafgit (pid 7)"
    [row] = doctor.check_leafgit()
    assert row["status"] == "ok" and "running on port 8765" in row["detail"]
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "python3 -m leafgitlike.cli")
    assert not ports.held_by(8765, "leafgit")


def test_bug_051_a_trial_is_saved_after_its_first_epoch_and_every_five_minutes(
    tmp_path, monkeypatch
):
    """The checkpoint came only every 5 epochs: a trial stopped before that could not be resumed at
    all, and with epochs of ten minutes a power cut lost up to 50 minutes of training."""
    X = np.random.default_rng(0).normal(size=(80, 4)).astype("float32")
    data = core.prepare(X, (X[:, 0] > 0).astype(int), "classification", seed=0)
    saved: list[int] = []
    real = torch.save

    def save(state, path):
        saved.append(state["epoch"])
        real(state, path)

    monkeypatch.setattr(core.torch, "save", save)
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path / "t"))
    monkeypatch.delenv("DLNET_CKPT_EVERY", raising=False)
    cfg = {"family": "mlp", "width": 8, "depth": 1, "dropout": 0.0}
    core.train_full(build_model(cfg, 4, 2), data, 3e-3, 1e-4, 32, 7)
    assert saved == [1, 5, 7]
    saved.clear()
    monkeypatch.setattr(core, "CKPT_SECONDS", 0.0)  # every epoch takes longer than the limit
    core.train_full(build_model(cfg, 4, 2), data, 3e-3, 1e-4, 32, 4)
    assert saved == [1, 2, 3, 4]


def test_bug_052_a_weak_validation_part_does_not_make_a_trained_network_untrained():
    """An HSI block split had 148 validation pixels of a class mix unlike the test blocks: val 0.306
    against a majority share of 0.324, but test 0.479 against 0.24. The leaderboard told the user to
    treat the packages as untrained. The sentence now weighs the test score as well."""
    val, test = [0] * 33 + [1] * 34 + [2] * 33, [0] * 240 + [1] * 380 + [2] * 380
    top, refs = _top(0.306, 0.093, 0.479), [_ref("svm", 0.338, 0.463)]
    v = export.verdict(top, refs, 100, "classification", n_test=1000)

    def text(test_score):
        data = {"primary": "accuracy", "yva": np.asarray(val), "yte": np.asarray(test)}
        row = {**_row(), "test": {**_row()["test"], "score": test_score}}
        return "\n".join(export._leaderboard_md("classification", data, [row], [], v, {}))

    md = text(0.479)
    assert "untrained" not in md and "always predicting" not in md
    assert "test score 0.479 is above the majority-class score 0.38" in md
    assert "--cv-splits" in md and "within the noise (0.093) of the majority-class score 0.34" in md
    md = text(0.381)  # no better on test either
    assert "not better than always predicting the same answer" in md and "untrained" in md


def test_bug_053_an_agent_without_a_shell_can_do_what_the_project_rules_ask_before_training(
    tmp_path, monkeypatch
):
    """AGENTS.md asks for `dlnet project check` and pytest before the training. A real agent at the
    permission `accept_edits` has no shell, so it trained first and said it could not check."""
    from dlnet import mcp_schema
    from dlnet.exp import gate, lifecycle
    from dlnet.project import skeleton

    root, _ = _bug_033_project(tmp_path, monkeypatch)
    lifecycle.start(root, "a learning rate that learns")
    report = gate.check(root, "E001")
    assert report["ok"], report["steps"]  # the project's real tests and check, no run needed
    tool = next(t for t in mcp_schema.TOOLS if t["name"] == "dlnet_experiment")
    assert "check" in tool["inputSchema"]["properties"]["action"]["enum"]
    rules = " ".join(skeleton.AGENTS.split())
    assert "`dlnet exp check E0NN`" in rules and "action `check`" in rules


def test_bug_054_update_without_the_github_api(monkeypatch, capsys):
    """`api.github.com` timed out (and answers only 60 calls per hour and address, shared by a whole
    campus network): `dlnet update` ended with `<urlopen error timed out>` and nothing to do, while
    the release page and its files could be reached."""
    import urllib.error

    from dlnet import cli, netutil, selfmanage

    def down(url, timeout=15):
        raise urllib.error.URLError("timed out")

    tag = f"https://github.com/{selfmanage.REPO}/releases/tag/v99.0.0"
    monkeypatch.setattr(selfmanage, "detect_install", lambda via=None: selfmanage._make("rpm", "/opt/dlnet", "t"))  # fmt: skip
    monkeypatch.setattr(netutil, "get_json", down)
    monkeypatch.setattr(netutil, "final_url", lambda url, timeout=15: tag)
    assert cli.main(["update", "--check"]) == 1
    assert "latest 99.0.0: an update exists" in capsys.readouterr().out
    monkeypatch.setattr(netutil, "final_url", down)
    assert cli.main(["update", "--check"]) == 2
    err = capsys.readouterr().err
    assert "urlopen" not in err and "timed out" in err
    assert "check the network" in err and "releases/latest" in err  # what to do next


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_bug_055_a_job_of_a_dead_process_nobody_waited_for_is_lost_not_running(tmp_path):
    """In a container without an init (`podman run` without `--init`) a killed dashboard leaves its
    job process as a zombie: ended, but its id still answers signal 0. The job and its trial stayed
    `running` for ever and `dlnet trials resume` refused ("stop it before resuming")."""
    import subprocess
    import time

    from dlnet import service
    from dlnet.exp import agents

    owner = subprocess.Popen([sys.executable, "-c", "pass"])  # not waited for: a zombie
    try:
        deadline = time.time() + 30
        while ") Z " not in Path(f"/proc/{owner.pid}/stat").read_text() and time.time() < deadline:
            time.sleep(0.02)
        assert not service.pid_alive(owner.pid)
        assert agents.pid_alive is service.pid_alive  # one rule for jobs and for agent claims
        ws = service.Workspace(tmp_path / "w")
        (ws.root / "jobs").mkdir(exist_ok=True)
        state = {"id": "job-0101010101-000001", "kind": "train", "title": "t", "status": "running",
                 "argv": ["x"], "created": 1.0, "owner": owner.pid}  # fmt: skip
        (ws.root / "jobs" / f"{state['id']}.json").write_text(json.dumps(state))
        jobs = service.Jobs(ws)
        assert jobs.jobs[state["id"]].status == "lost"
        jobs.shutdown()
    finally:
        owner.wait()


def test_bug_055_a_trial_is_lost_when_the_server_that_ran_it_ends_later(tmp_path):
    """The dashboard was started again while the job's process was still ending: it left the job to
    that process and never looked again, so the trial was `running` until the next start."""
    import subprocess

    from dlnet import service, trials

    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    ws = service.Workspace(tmp_path / "w")
    (ws.root / "jobs").mkdir(exist_ok=True)
    state = {"id": "job-0101010101-000001", "kind": "train", "title": "t", "status": "running",
             "argv": ["x"], "created": 1.0, "owner": owner.pid}  # fmt: skip
    f = ws.root / "jobs" / f"{state['id']}.json"
    f.write_text(json.dumps(state))
    jobs = service.Jobs(ws)
    try:
        tr = trials.Trials(ws, jobs)
        assert tr._job(state["id"])["status"] == "running"  # the other server is at work
        assert tr._job("job-0101010101-00000f") is None  # no such job
        owner.kill()
        owner.wait()
        assert tr._job(state["id"])["status"] == "lost"
        assert json.loads(f.read_text())["status"] == "lost"
    finally:
        owner.kill()
        owner.wait()
        jobs.shutdown()


def test_bug_055_a_job_that_ended_while_we_looked_is_not_called_lost(tmp_path, monkeypatch):
    """Its server writes the end of the job and exits: between our reading of the file (`running`)
    and our look at the process. The result must not be replaced by `lost`."""
    from dlnet import service

    ws = service.Workspace(tmp_path / "w")
    jobs = service.Jobs(ws)
    state = {"id": "job-0101010101-000001", "kind": "train", "title": "t", "status": "running",
             "argv": ["x"], "created": 1.0, "owner": 12345}  # fmt: skip
    f = ws.root / "jobs" / f"{state['id']}.json"
    f.write_text(json.dumps(state))

    def ends_now(pid):
        f.write_text(json.dumps({**state, "status": "succeeded", "finished": 2.0}))
        return False

    monkeypatch.setattr(service, "pid_alive", ends_now)
    try:
        assert jobs.state_of(state["id"])["status"] == "succeeded"
        assert json.loads(f.read_text())["status"] == "succeeded"
    finally:
        jobs.shutdown()


@pytest.mark.regression
def test_meta_record_names_its_run_without_a_path(tmp_path):
    """A meta store is shared between people: its `run` field is a hash, not the folder."""
    from dlnet import novelty

    out = tmp_path / "some-user" / "run"
    rid = novelty.run_id(out)
    assert len(rid) == 16 and "some-user" not in rid and rid == novelty.run_id(out)


@pytest.mark.regression
def test_pack_a_git_name_equal_to_a_public_name_does_not_change_the_library_text(tmp_path):
    """`dlnet pack` wrote `url = {https://github.com/<email>/DLNet}` when git user.name was the owner
    of DLNet's URL: the name is private on the machine, public in the library's own text."""
    from dlnet import pack_private

    me = pack_private.Private()
    me.add("Duy-Huan", "<name>")
    me.public = ["https://github.com/Duy-Huan/DLNet"]
    assert me.clean("https://github.com/Duy-Huan/DLNet by Duy-Huan") == (
        "https://github.com/Duy-Huan/DLNet by <name>"
    )
    (tmp_path / "CITATION.bib").write_text(
        "url = {https://github.com/Duy-Huan/DLNet} rasbt Duy-Huan"
    )
    (tmp_path / "a.md").write_text("see https://github.com/Duy-Huan/DLNet")
    (tmp_path / "log.md").write_text("by Duy-Huan")
    assert me.leaks(tmp_path, skip=("CITATION.bib",)) == ["log.md (<name>)"]


@pytest.mark.regression
def test_bug_056_mcp_register_writes_the_file_claude_code_reads(tmp_path, monkeypatch):
    """BUG-056: with CLAUDE_CONFIG_DIR set, Claude Code reads `$CLAUDE_CONFIG_DIR/.claude.json`.
    `dlnet mcp register claude` wrote `~/.claude.json`, said "registered", and Claude Code showed
    no server."""
    from dlnet import mcp_clients

    home, cfg = tmp_path / "home", tmp_path / "cfg"
    home.mkdir()
    monkeypatch.setattr(mcp_clients.Path, "home", classmethod(lambda c: home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))
    done = mcp_clients.connect_stdio("claude", "/usr/bin/dlnet", ["mcp", "--stdio"])
    f = cfg / ".claude.json"
    assert done["file"] == str(f) and not (home / ".claude.json").exists()
    assert json.loads(f.read_text())["mcpServers"]["dlnet"]["command"] == "/usr/bin/dlnet"
    assert mcp_clients.disconnect("claude")["file"] == str(f)
    assert json.loads(f.read_text())["mcpServers"] == {}
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")  # set but empty: the default, as for CODEX_HOME
    assert mcp_clients.config_path("claude") == home / ".claude.json"


@pytest.mark.regression
def test_bug_056_no_test_and_no_qa_shell_sees_the_real_claude_config_dir():
    """The fix makes DLNet honour the variable, so everything that only changes HOME has to drop it:
    otherwise a test or a QA row would write the owner's real Claude Code configuration."""
    import importlib.util
    from pathlib import Path

    assert "CLAUDE_CONFIG_DIR" not in os.environ
    qa = Path(__file__).resolve().parents[1] / "qa"
    spec = importlib.util.spec_from_file_location("qa_run_scenarios_056", qa / "run_scenarios.py")
    rs = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rs
    try:
        spec.loader.exec_module(rs)
        assert "unset CLAUDE_CONFIG_DIR" in rs.prelude("", "/tmp/s", "/home/u")
    finally:
        del sys.modules[spec.name]
    text = (qa / "matrix" / "run_matrix.py").read_text()
    assert '"unset CLAUDE_CONFIG_DIR ' in text.split("export HOME=", 1)[0]


class _TokenIntoALayer:
    """A learned token expanded over the batch and handed straight to a layer (timm attention
    pooling, a class token in front of a projection): the layer gets a VIEW of a parameter."""

    SOURCE = """
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, 6))
        self.scale = nn.Parameter(torch.ones(1), requires_grad=False)
        self.q, self.out = nn.Linear(6, 4), nn.Linear(4, 2)

    def forward(self, x):
        return self.out(self.q(self.token.expand(len(x), -1)) * self.scale)


def build_model(*a):
    return Net()
"""


@pytest.mark.regression
def test_bug_057_a_view_of_a_parameter_does_not_stop_the_cost_model(tmp_path, monkeypatch):
    """BUG-057: torch's FLOP counter raises AssertionError ("Expected gradient function to be set")
    without gradients when a layer gets a view of a parameter. A design with `attn_pool` among its
    candidates ended there, after the search, without a result."""
    pytest.importorskip("torch")
    import importlib

    from dlnet.zoo import cost

    (tmp_path / "token_net_057.py").write_text(_TokenIntoALayer.SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    net = importlib.import_module("token_net_057").Net()
    c = cost.model_cost(net, (6,))
    assert c["flops"] == 2 * (6 * 4 + 4 * 2) and c["params"] == 6 + 1 + 28 + 10
    # the network is used after the measurement: what was trained still is, what was frozen too
    assert {n for n, p in net.named_parameters() if not p.requires_grad} == {"scale"}


@pytest.mark.regression
def test_bug_057_the_benchmark_measures_such_a_network_too(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from dlnet import benchmark_measure

    (tmp_path / "model.py").write_text(_TokenIntoALayer.SOURCE)
    (tmp_path / "config.yaml").write_text(
        json.dumps({"in_dim": 6, "out_dim": 2, "arch": {"input": {"dims": [6]}}})
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "model", raising=False)
    res = benchmark_measure.measure(tmp_path)
    monkeypatch.delitem(sys.modules, "model", raising=False)
    assert res == {"params": 45, "flops": 2 * (6 * 4 + 4 * 2), "shape": [1, 6]}


@pytest.mark.regression
@pytest.mark.parametrize("error", [AssertionError, KeyError, RuntimeError])
def test_bug_057_one_candidate_that_cannot_be_costed_does_not_end_the_design(
    error, monkeypatch, capsys
):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from dlnet import design_run
    from dlnet.zoo import cost

    def estimate(build, c, *a, **k):
        if c["family"] == "odd":
            raise error("Expected gradient function to be set")
        return {"params": 1, "flops": 10, "act_mb": 0.0, "vram_mb": 0.0}

    monkeypatch.setattr(cost, "estimate", estimate)
    plugin = SimpleNamespace(zoo_input=lambda data: ("vec", (6,)), build_model=None)
    args = SimpleNamespace(max_flops=None, max_vram=None, max_params=None)
    cands = [{"family": "odd"}, {"family": "plain"}]
    kept = design_run._apply_cost_model(plugin, {"in_dim": 6, "out_dim": 2}, cands, args)
    assert [c["family"] for c in kept] == ["odd", "plain"] and "flops" not in kept[0]
    assert "odd: not costed" in "".join(capsys.readouterr())


def test_bug_058_one_slow_network_or_the_hparams_stage_is_not_silent(monkeypatch):
    """BUG-058: progress lines came only when a network was finished, and the parameter estimation
    had none: a 2 h design on hyperspectral data said nothing for 26 minutes (stress row S8)."""
    from dlnet import clock, search

    t = [0.0]
    monkeypatch.setattr(clock.time, "monotonic", lambda: t[0])
    lines: list[str] = []
    clock.start("time")
    clock.report_to(lines.append, 7200)
    clock.stage("hparams")
    t[0] = 59
    clock.spend(1)  # called by the trainer after every epoch
    assert lines == []
    t[0] = 61
    clock.spend(1)
    t[0] = 100
    clock.spend(1)  # less than a minute after the last line
    assert lines == ["[progress] hparams: 2 epochs trained so far, 1 of 120 min"]
    beat = search.Heartbeat(lines.append, "[search] rung 1 (4 ep)", 3)  # its loop said something
    t[0] = 150
    clock.spend(1)
    beat.tick(0.5)
    assert len(lines) == 1
    t[0] = 161
    beat.tick(0.75)  # a line of the search is a sign of life too: no second one right after it
    clock.spend(1)
    assert lines[1:] == ["[search] rung 1 (4 ep): 2/3 trained; best val=0.7500"]
    lines.clear()
    clock.start("work")
    t[0] = 1000
    clock.spend(5)  # a new clock reports to nobody until it is told to
    clock.report_to(lines.append, 400)
    t[0] = 1300
    clock.spend(5)
    assert lines == ["[progress] start: 10 of 400 epochs, 19 min"]


def test_bug_058_a_design_reports_from_its_training_loop(
    tabular_csv, tmp_path, monkeypatch, capsys
):
    from dlnet import cli, clock

    monkeypatch.setattr(clock, "EVERY", 0.0)  # every epoch is "a minute later"
    rc = cli.main(
        ["design", "--data", str(tabular_csv), "--target", "y", "--budget", "40ep", "--topk", "1",
         "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies", "--hparams", "off",
         "--out", str(tmp_path / "out")]
    )  # fmt: skip
    out, err = capsys.readouterr()
    assert rc == 0 and re.search(
        r"^\[progress\] search: \d+ of 40 epochs, 0 min$", err, re.MULTILINE
    ), err
    assert "[progress]" not in out  # stdout carries the result only


def test_bug_059_the_checks_of_an_experiment_use_the_python_that_trains_it(monkeypatch, tmp_path):
    """Installed DLNet, `dlnet env setup` done: `dlnet exp train` took DLNet's GPU environment (torch,
    pytest), `dlnet exp check` and `validate` took /usr/bin/python3 and stopped at "pytest is not
    installed". A python the project names itself still comes first."""
    from dlnet.exp import gate

    monkeypatch.setattr(gate.sys, "frozen", True, raising=False)
    monkeypatch.setattr(gate.shutil, "which", lambda name: f"/usr/bin/{name}")
    ready = str(tmp_path / "gpu" / "bin" / "python")
    monkeypatch.setattr(gate.gpuenv, "ready_python", lambda: ready)
    assert gate.project_python(tmp_path, gate.Options()) == ([ready], "DLNet's GPU environment")
    assert gate.project_python(tmp_path, gate.Options(python="mine")) == (["mine"], "--python")
    (tmp_path / "dlnet.project.yaml").write_text("test_python: /opt/env/bin/python\n")
    assert gate.project_python(tmp_path, gate.Options())[0] == ["/opt/env/bin/python"]
    (tmp_path / "dlnet.project.yaml").unlink()
    monkeypatch.setattr(gate.gpuenv, "ready_python", lambda: None)  # none, or stale after an update
    assert gate.project_python(tmp_path, gate.Options()) == (
        ["/usr/bin/python3"],
        "python3 on PATH",
    )


@pytest.mark.parametrize(("source", "hint"), [("python3 on PATH", True), ("--python", False)])
def test_bug_059_a_missing_pytest_names_the_environment_dlnet_can_make(source, hint):
    from dlnet.exp import gate

    res = {"returncode": 1, "timeout": False, "no_python": False, "python_source": source,
           "command": ["/usr/bin/python3", "-m", "pytest"],
           "tail": ["/usr/bin/python3: No module named pytest"]}  # fmt: skip
    step = gate._tests_step(res, 60)
    assert "pytest is not installed in /usr/bin/python3" in step["message"]
    assert "pip install pytest" in step["fix"] and ("dlnet env setup" in step["fix"]) is hint


# ------------------------------------------- BUG-060 / BUG-061: one scale for every split
def _split_result(name, scores, splits=None, epochs=12, tests=None):
    """A finalist whose run k scored `scores[k]` on split `splits[k]`."""
    tests = tests or scores
    r = {"cfg": {**_cfg(), "origin": name}, "epochs": epochs, "roles": ["top1"], "group": 0, "train_seconds": 1.0,
         "n_splits": len(set(splits or [0])),
         **search.summarize(scores, [{"score": t, "accuracy": t, "balanced_accuracy": t} for t in tests],
                            splits, 3)}  # fmt: skip
    return r


def _references_on_three_splits():
    """The SVM of Indian Pines: the split of the packages is much easier than the two others."""
    return export.mean_reference(
        [[{"name": n, "seconds": 0.1, "va": {"score": v[i], "accuracy": v[i], "balanced_accuracy": v[i]},
           "te": {"score": v[i], "accuracy": v[i], "balanced_accuracy": v[i]}}
          for n, v in (("svm", (0.34, 0.25, 0.22)), ("forest", (0.30, 0.31, 0.32)))]
         for i in range(3)]
    )  # fmt: skip


def test_bug_060_a_reference_is_read_on_the_splits_a_model_ran_on():
    """Was: top1 ran on split 0 only and met references averaged over splits 0, 1 and 2."""
    refs = _references_on_three_splits()
    assert [r["name"] for r in refs] == ["forest", "svm"]  # the mean over the three splits
    on = export.reference_on(refs, [0])
    assert [(r["name"], round(r["va"]["score"], 3)) for r in on] == [
        ("svm", 0.34),
        ("forest", 0.30),
    ]
    assert on[0]["te"]["score"] == pytest.approx(0.34)
    two = {r["name"]: r["va"]["score"] for r in export.reference_on(refs, [0, 1])}
    assert two["svm"] == pytest.approx(0.295) and two["forest"] == pytest.approx(0.305)
    assert export.reference_on(refs, [2, 0, 1]) is refs  # every split once: the stored means
    assert export.reference_on(refs, None) is refs  # nothing known about the runs
    one = [{"name": "m", "seconds": 1.0, "va": {"score": 0.8}, "te": {"score": 0.6}}]
    assert export.reference_on(one, [0, 0]) is one  # one split: nothing to choose


def test_bug_060_the_verdict_and_the_leaderboard_use_the_splits_of_top1(tmp_path):
    """Was: top1 with 0.345 on the easy split "beat" an SVM that scores 0.34 there."""
    d = _tab_data(200)
    top = _split_result("mlp", [0.345, 0.345], [0, 0])
    export.export(tmp_path / "o", plugins.get_plugin("tabular"), d, {"task": "classification"}, [top],
                  _references_on_three_splits(), 0)  # fmt: skip
    board = json.loads((tmp_path / "o" / "leaderboard.json").read_text())
    v = board["verdict"]
    assert v["best_reference"] == "svm" and v["best_reference_val"] == pytest.approx(0.34)
    assert v["val_margin"] == pytest.approx(0.005) and v["reference_splits"] == [0]
    svm = next(r for r in board["reference"] if r["name"] == "svm")
    assert svm["n_splits"] == 3 and [s["val"] for s in svm["splits"]] == [0.34, 0.25, 0.22]
    assert svm["val"] == pytest.approx(0.27) and svm["splits"][0]["test"] == 0.34
    md = (tmp_path / "o" / "leaderboard.md").read_text()
    assert "mean over 3 splits" in md and "top1 ran on split 1 of 3" in md


def test_bug_060_a_run_on_every_split_keeps_the_mean_reference(tmp_path):
    d = _tab_data(200)
    top = _split_result("mlp", [0.5, 0.4, 0.4], [0, 1, 2])
    export.export(tmp_path / "o", plugins.get_plugin("tabular"), d, {"task": "classification"}, [top],
                  _references_on_three_splits(), 0)  # fmt: skip
    v = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["verdict"]
    assert v["best_reference"] == "forest" and "reference_splits" not in v
    assert "top1 ran on split" not in (tmp_path / "o" / "leaderboard.md").read_text()


def test_bug_061_models_on_different_splits_are_ranked_on_one_scale(tmp_path):
    """Was: one run on the easy split (0.40) came before a model with 0.44 there and 0.35 on average."""
    a = _split_result("good", [0.44, 0.32, 0.29], [0, 1, 2])
    b = _split_result("lucky", [0.40], [0])
    c = _split_result("mid", [0.42, 0.30], [0, 1])
    order = search.final_order([b, c, a])
    assert [r["cfg"]["origin"] for r in order] == ["good", "mid", "lucky"]
    adj = {r["cfg"]["origin"]: r["val_adjusted"] for r in order}
    # the splits differ by 0.12 and 0.15: b and c are what they would be over all three
    assert adj["good"] == pytest.approx(0.35) and adj["mid"] == pytest.approx(0.33)
    assert adj["lucky"] == pytest.approx(0.31)
    search.assign_groups(order, ordered=True)
    d = _tab_data(200)
    search.annotate_noise(order, d)
    for r in order:
        r["roles"] = []
    export.export(tmp_path / "o", plugins.get_plugin("tabular"), d, {"task": "classification"}, order,
                  _references_on_three_splits(), 0)  # fmt: skip
    rows = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"]
    assert [r["val_adjusted"] for r in rows] == [0.35, 0.33, 0.31]
    assert rows[1]["runs"]["split"] == [0, 1] and rows[2]["runs"]["run"] == [0]
    md = (tmp_path / "o" / "leaderboard.md").read_text()
    assert "did not all run on the same splits" in md and "top3 0.31" in md


def test_bug_061_equal_splits_or_unknown_splits_keep_the_plain_means():
    a = _split_result("a", [0.4, 0.2], [0, 1])
    b = _split_result("b", [0.5, 0.2], [0, 1])
    old = {"val_adjusted": 9.0}  # of an earlier ordering
    assert [r["cfg"]["origin"] for r in search.final_order([{**a, **old}, b])] == ["b", "a"]
    assert not any("val_adjusted" in r for r in search.final_order([{**a, **old}, b]))
    bare = {"cfg": {"origin": "x"}, "epochs": 12, "val_mean": 0.45}
    assert search.same_split_scores([a, bare]) == [a["val_mean"], 0.45]
    # no split in common and no third model that links them: the split effect cannot be known
    lone = _split_result("c", [0.9], [2])
    assert search.same_split_scores([a, lone]) == [a["val_mean"], 0.9]


def test_bug_061_a_failed_run_keeps_the_numbers_of_the_others_in_place():
    """Was: run 1 failed and run 2 was stored as run 1, so later comparisons paired other seeds."""
    calls = []

    def flaky(cfg, i, o):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError("out of memory")
        return build_model(cfg, i, o)

    ran = []
    folds = [_tab_data(seed=i) for i in range(3)]
    vals, tests, _, n_splits = search.eval_runs(
        _cfg(), folds, flaky, 1, 3, time.time() + 60, ran=ran
    )
    assert ran == [0, 2] and len(vals) == 2 and n_splits == 2
    runs = search.summarize(vals, tests, ran, len(folds))["runs"]
    assert runs["run"] == [0, 2] and runs["split"] == [0, 2]
    from dlnet.paper.compare import paired_runs

    top = {"run": [0, 1, 2], "test": [0.5, 0.9, 0.7]}
    assert paired_runs({"run": [0, 2], "test": [0.6, 0.9]}, top) == pytest.approx(
        {"n": 2, "diff": 0.15, "t": 3.0, "p": 0.2048}, abs=1e-3
    )
    assert paired_runs({}, {})["n"] == 0


def test_bug_061_a_proposal_scored_on_fewer_runs_is_not_adopted(monkeypatch):
    """Was: the budget ended after run 0 (the easy split) and its score met a mean over 3 splits."""
    d = _tab_data()
    res = [_split_result("mlp", [0.5, 0.2, 0.2], [0, 1, 2])]
    monkeypatch.setattr(hparams, "estimate", lambda *a, **k: {"lr": 5e-3, "batch": 64, "wd": 2e-4})
    monkeypatch.setattr(hparams, "_refine_cost", lambda r, d: (0.0, 0.0))
    monkeypatch.setattr(hparams, "_estimate_epochs", lambda r, d: 0)
    import dlnet.search

    def one_run(*a, ran, **k):
        ran.append(0)
        return [0.9], [{"score": 0.9}], 0.0, 1

    monkeypatch.setattr(dlnet.search, "eval_runs", one_run)
    out = hparams.refine(res, d, build_model, time.time() + 60, log=lambda *_: None, folds=[d] * 3)
    assert out[0]["hparams"]["adopted"] == "searched" and out[0]["n_seeds"] == 3
    assert out[0]["hparams"]["skipped"] == "fewer runs"


# --------------------------------------- BUG-060, BUG-062, BUG-063: `dlnet benchmark` / `study`
def _bench_workspace(tmp_path, monkeypatch, **board):
    """A workspace with one small package `runs/r/top1`, a data file, a network of the user and a
    leaderboard; trials are records in a dict (nothing trains)."""
    import types

    from dlnet import benchmark, service

    pkg = tmp_path / "runs" / "r" / "top1"
    pkg.mkdir(parents=True)
    (pkg / "train.py").write_text("")
    (pkg / "config.yaml").write_text(json.dumps({"plugin": "tabular", "task": "classification", "arch": {
        "lr": 1e-3, "wd": 0.0, "batch": 8}, "recipe": {"epochs": 2}}))  # fmt: skip
    (tmp_path / "runs" / "r" / "leaderboard.json").write_text(
        json.dumps({"top_k": [{"name": "top1", "n_splits": 1}], **board})
    )
    (tmp_path / "d.csv").write_text("a,y\n1,0\n")
    (tmp_path / "net.py").write_text(
        "from torch import nn\nclass Net(nn.Linear):\n    pass\n", encoding="utf-8"
    )
    store: dict = {}

    def start(package, data, hp, title="", view=None):
        tid = f"tr-{len(store)}"
        store[tid] = {"id": tid, "status": "running", "error": None, "seed": hp["seed"]}
        return store[tid]

    def cancel(tid):
        store[tid]["status"] = "cancelled"

    fake = types.SimpleNamespace(ws=service.Workspace(tmp_path), store=store, start=start, cancel=cancel,
                                 get=lambda tid: store[tid], path=lambda tid: tmp_path / tid)  # fmt: skip
    monkeypatch.setattr(benchmark.bm, "preflight", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(benchmark.bm, "measure", lambda pkg: {"params": 10, "flops": 20})
    return benchmark.Benchmarks(fake), store


def _bench(b, grid=(0.01,), **kw):
    return b.start(["net.py:Net"], ["runs/r"], "d.csv", {"target": "y"}, seeds=3, grid=grid, slots=9,
                   name="b", driver=False, **kw)  # fmt: skip


THREE_SPLITS = {"name": "svm", "val": 0.27, "test": {"score": 0.3}, "n_splits": 3,
                "splits": [{"val": 0.34, "test": 0.36}, {"val": 0.25, "test": 0.27}, {"val": 0.22, "test": 0.27}]}  # fmt: skip


def _to_the_end(b, store, val):
    """Let every trial succeed with `val` plus a small noise of its own until the benchmark ends."""
    for _ in range(9):
        for n, t in enumerate(store.values()):
            if t["status"] == "running":
                v = val + n * n * 37 % 11 / 1000
                t.update(status="succeeded", seconds=1.0, epochs_done=2,
                         final={"val": {"score": v}, "test": {"score": v}})  # fmt: skip
        g = b.get("b")
        if g["status"] != "running":
            break
    assert g["status"] == "done", g["error"]
    return g


def test_bug_060_a_benchmark_compares_a_reference_on_the_split_of_the_packages(
    tmp_path, monkeypatch
):
    """Was: every network trained on one split, the SVM entered with its mean over three: a network
    with 0.30 was "better" than an SVM that scores 0.34 on that split."""
    b, store = _bench_workspace(tmp_path, monkeypatch, reference=[THREE_SPLITS])
    _bench(b)
    g = _to_the_end(b, store, 0.30)
    svm = next(n for n in g["nets"] if n["kind"] == "reference")
    assert (svm["val"], svm["test"]) == (0.34, 0.36)
    row = next(r for r in g["analysis"]["rows"] if r["kind"] == "reference")
    assert row["verdict"] == "worse" and -0.045 < row["delta"] < -0.03


def test_bug_060_a_reference_of_an_older_run_with_several_splits_is_not_compared(
    tmp_path, monkeypatch
):
    old = {k: v for k, v in THREE_SPLITS.items() if k in ("name", "val", "test")}
    b, store = _bench_workspace(tmp_path, monkeypatch, reference=[old])
    (tmp_path / "runs" / "r" / "reference").mkdir()
    (tmp_path / "runs" / "r" / "reference" / "results.json").write_text(
        json.dumps([{"name": "svm", "n_splits": 3}])
    )
    _bench(b)
    g = _to_the_end(b, store, 0.30)
    row = next(r for r in g["analysis"]["rows"] if r["kind"] == "reference")
    assert row["verdict"] == "not compared" and row["delta"] is None and row["p"] is None
    assert "mean over 3 splits" in row["words"] and "dlnet design" in row["words"]
    cell = next(t for t in g["analysis"]["table"] if t["kind"] == "reference")
    assert cell["val"] == {"mean": None, "sd": None, "n": 0} and cell["failed"] == {}
    assert g["analysis"]["family"] == 1  # it takes no part in the Holm adjustment
    assert any("No comparison for: svm" in h for h in g["analysis"]["headline"])
    files = b.export("b")
    md = (tmp_path / files["md"]).read_text(encoding="utf-8")
    assert "svm: not compared: " in md and "Seeds that did not train" not in md
    assert r"svm & classical reference" in (tmp_path / files["tex"]).read_text(encoding="utf-8")


def test_bug_062_references_of_another_data_file_are_not_compared(tmp_path, monkeypatch):
    """Was: `--data` could be another file than the one of the design; the networks were trained on
    it and the stored score of the SVM, made on the old file, was compared without a word."""
    from dlnet.project.manifest import file_digests

    one = {"name": "svm", "val": 0.34, "test": {"score": 0.36}}
    b, _ = _bench_workspace(tmp_path, monkeypatch, reference=[one])
    board = tmp_path / "runs" / "r" / "leaderboard.json"
    same = file_digests(data=tmp_path / "d.csv", gt=None)
    assert list(same) == ["data"] and len(same["data"]) == 64
    assert file_digests(data=tmp_path) == {}  # a folder has no digest

    def reference(digests):
        old = json.loads(board.read_text())
        old["replay_info"] = {"data_sha256": digests}
        board.write_text(json.dumps(old))
        return b.baselines(["runs/r"], same)[1][0]

    assert reference(same)["val"] == 0.34
    other = reference({"data": "0" * 64, "gt": "1" * 64})
    assert other["val"] is None and "another file" in other["error"]


def test_bug_062_a_design_stores_the_digest_of_its_data(tabular_csv, tmp_path):
    from dlnet.project.manifest import sha256_file

    out = tmp_path / "out"
    assert cli.main(["design", "--data", str(tabular_csv), "--target", "y", "--budget", "8ep", "--topk", "1",
                     "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies", "--hparams", "off",
                     "--out", str(out)]) == 0  # fmt: skip
    info = json.loads((out / "leaderboard.json").read_text())["replay_info"]
    assert info["data_sha256"] == {"data": sha256_file(tabular_csv)}


def test_bug_062_a_benchmark_never_mixes_the_results_of_two_data_files(tmp_path, monkeypatch):
    """Was: the data file changed and the same command showed (or went on with) the old results."""
    from dlnet.service import ServiceError

    b, _store = _bench_workspace(tmp_path, monkeypatch)
    _bench(b)
    _bench(b)  # the same file: goes on
    (tmp_path / "d.csv").write_text("a,y\n2,1\n")
    with pytest.raises(ServiceError, match=r"d\.csv changed since .*never mixed"):
        _bench(b)


def test_bug_062_a_pack_is_not_made_with_a_data_file_that_changed(tmp_path):
    """Was: the pack found the data by its name and stored the hash of the file as it is now, so a
    pack of old results named data they were not made with."""
    from dlnet import pack
    from dlnet.project.manifest import sha256_file
    from dlnet.service import ServiceError

    data = tmp_path / "d.csv"
    data.write_text("a,y\n1,0\n")
    made_with = {"data": sha256_file(data)}
    assert (
        pack.data_entries({"data": data}, tmp_path / "o", False, made_with)[0]["sha256"]
        == made_with["data"]
    )
    data.write_text("a,y\n2,1\n")
    with pytest.raises(
        ServiceError, match=r"d\.csv is not the file the results were made with"
    ) as exc:
        pack.data_entries({"data": data}, tmp_path / "o", False, made_with)
    assert exc.value.error_id == "E-DATA-MISSING"
    assert pack.data_entries(
        {"data": data}, tmp_path / "o", False, None
    )  # a run that stored no hash


def test_bug_063_a_failed_benchmark_tries_again_what_did_not_train(tmp_path, monkeypatch):
    """Was: after a passing cause (disk full, GPU taken) the same command failed at once: the failed
    trainings and "no learning rate of the grid trained" were kept."""
    b, store = _bench_workspace(tmp_path, monkeypatch)
    _bench(b, grid=(0.01, 0.003))
    first = dict(store)
    for i, t in enumerate(store.values()):  # yours fails, the baseline trains
        t.update(status="failed", error="No space left on device")
        if i >= 2:
            t.update(status="succeeded", seconds=1.0, epochs_done=2, final={"val": {"score": 0.5}})
    g = b.get("b")
    assert g["status"] == "failed" and next(n for n in g["nets"] if n["id"] == "original")["error"]
    for t in store.values():
        if t["status"] == "running":
            t["status"] = "cancelled"
    before = set(store)
    g = _bench(b, grid=(0.01, 0.003))
    assert g["status"] == "running" and not any(n.get("error") for n in g["nets"])
    again = [it for it in g["items"] if it["trial"] and it["trial"] not in before]
    assert {(it["variant"], it["phase"]) for it in again} >= {("original", "tune")}
    kept = next(it for it in g["items"] if it["variant"] == "b1" and it["phase"] == "tune")
    assert kept["trial"] in first  # what finished is not trained twice
    _to_the_end(b, store, 0.6)


def test_bug_064_the_known_network_that_is_identical_is_named_among_many_of_its_structure():
    """Was: the nearest networks were cut to three by their structure alone, so with four known
    networks of one structure (other widths) the identical one could be left out, and the check did
    not say that the design exists already."""
    from dlnet import novelty

    def spec(width):
        return [{"op": "linear", "out": width}, {"op": "act"}, {"op": "linear", "out": 2}]

    entries = [novelty._entry("run", f"run:r{w}", f"r{w}/top1", spec(w), run=f"r{w}", rank=1)
               for w in (8, 16, 32, 64, 128)]  # fmt: skip
    info = {"entries": 5, "bytes": 0, "date": None, "skipped": [], "files": 5}
    idx = novelty.Index({"run": {"info": info, "entries": entries}}, [], 0.0)
    # by name r8 is the last of the five
    out = novelty.check(spec(8), idx)
    assert out["identical_to"] == "r8/top1" and out["nearest"][0]["name"] == "r8/top1"
    assert len(out["nearest"]) == novelty.TOP
    assert "equal `r8/top1`" in out["statement"]
    assert novelty.check(spec(256), idx)["identical_to"] is None


@pytest.mark.parametrize(
    ("system", "line"),
    [
        ("linux", "dlnet design --data 'my data/a b.csv' --target 'land cover' --budget 10m"),
        ("win32", 'dlnet design --data "my data/a b.csv" --target "land cover" --budget 10m'),
    ],
)
def test_bug_065_the_commands_dlnet_start_prints_can_be_copied(monkeypatch, capsys, system, line):
    """Was: a path or a column name with a space was printed without quotes, so the next command
    that the first run proposes stopped at "unrecognized arguments"."""
    from types import SimpleNamespace

    from dlnet import cli_util, start

    monkeypatch.setattr(cli_util.sys, "platform", system)
    board = {"metric": "accuracy", "top_k": []}
    start._results(SimpleNamespace(json=False, out="o"), board, Path("o/run"), Path("my data/a b.csv"),
                   "land cover")  # fmt: skip
    assert line in capsys.readouterr().out


# ------------------------------------------- BUG-066: `dlnet pack` took out ordinary words
def test_bug_066_ordinary_settings_are_not_private_text(tmp_path, monkeypatch):
    """Was: `dlnet mlflow set URL --experiment dlnet` made every pack hold `from <mlflow> import core`,
    and MLFLOW_TRACKING_INSECURE_TLS=false turned `"dirty": false` into `"dirty": <mlflow>`."""
    from dlnet import mlflow_cli
    from dlnet.pack_private import Private

    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "false")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "12000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "4711471147")
    monkeypatch.setenv("GOOGLE_AUTH_ENABLED", "False")
    monkeypatch.setenv("MAX_OUTPUT_TOKENS", "64000")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "labuser")
    mlflow_cli.configure(
        tmp_path,
        {"uri": "http://minipc.example:5000", "experiment": "dlnet", "token": "mlf-0123"},
    )
    me = Private.collect([tmp_path], tmp_path)
    plain = '{"dirty": false, "epochs": 12000, "n": 64000, "id": 4711471147, "dlnet": "2.19.0"}'
    assert me.clean(plain, ".json") == plain
    assert me.clean("from dlnet import core\n", ".py") == "from dlnet import core\n"
    text = me.clean("labuser at http://minipc.example:5000 with mlf-0123")
    assert text == "<mlflow> at <mlflow> with <mlflow>"


def test_bug_066_a_user_name_that_is_also_a_name_in_the_code_leaves_the_code_alone(tmp_path):
    """Was: for a user called "student" the pack changed `student = Net()` to `<user> = Net()`."""
    from dlnet.pack_private import Private

    me = Private()
    me.add("student", "<user>")
    code = "\x0cdef load_student(student):\n    return student.x  # by student\n\nHOME = '/data/student/a'\n"
    out = me.clean(code, ".py")
    assert out == (
        "\x0cdef load_student(student):\n    return student.x  # by <user>\n\nHOME = '/data/<user>/a'\n"
    )
    compile(out, "x.py", "exec")
    (tmp_path / "x.py").write_text(out)
    assert me.leaks(tmp_path) == [] and me.found_in(out, ".py") == []
    (tmp_path / "x.py").write_text(code)
    assert me.leaks(tmp_path) == ["x.py (<user>)"] and me.found_in(code, ".py") == ["<user>"]
    broken = "student = (\n"  # not Python after all: cleaned like any text
    assert me.clean(broken, ".py") == "<user> = (\n"
    assert me.clean('{"by": "student"}', ".json") == '{"by": "<user>"}'


# ------------------------------- BUG-067: a client of the MCP server could plant code and read tokens
@pytest.mark.parametrize(
    "path",
    [
        ".env/dlnet-env.json",  # the container: DLNet puts /workspace/.env first on its import path
        ".env/torch/__init__.py",
        ".git/hooks/pre-commit",
        ".git/config",
        "paper/.git/hooks/post-merge",
        ".claude/settings.json",  # hooks of the agent `dlnet chat` starts in this folder
        ".mcp.json",
        ".dlnet/registry/worktrees.json",
        ".dlnet/worktrees/E001/.git",
        "Packs/x/reproduce.py",  # the same folder as packs/ on Windows and macOS
        "RUNS/r/top1/train.py",
    ],
)
def test_bug_067_a_client_cannot_write_what_runs_by_itself(tmp_path, path):
    """Was: only the visible folders DLNet writes were closed; `.env` (torch of the container),
    `.git` and `.claude` (hooks) could be written, so a client could run its own code."""
    from dlnet import service

    ws = service.Workspace(tmp_path)
    with pytest.raises(service.ServiceError, match="cannot be written"):
        ws.write(path, b"x")
    with pytest.raises(service.ServiceError, match="cannot be written"):
        ws.write_chunk(path, b"x")
    assert not (tmp_path / path).exists()
    assert service.Workspace(tmp_path, sandbox=False).write(path, b"x")["bytes"] == 1


def test_bug_067_an_agent_still_writes_its_experiment_and_the_data(tmp_path):
    from dlnet import service

    ws = service.Workspace(tmp_path)
    for path in ("data/a.csv", "notes.md", ".gitignore", ".agents/memory.md",
                 ".dlnet/worktrees/E001/src/net.py", ".dlnet/worktrees/E001/.agents/memory.md"):  # fmt: skip
        assert ws.write(path, b"x")["path"] == path


def test_bug_067_the_folder_of_the_torch_build_is_closed_wherever_it_is(tmp_path, monkeypatch):
    from dlnet import service

    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "torch-here"))
    monkeypatch.setenv("DLNET_GPU_ENV", str(tmp_path / "gpu-here"))
    ws = service.Workspace(tmp_path)
    assert ws.write_protected(tmp_path / "torch-here" / "torch" / "x.py")
    assert ws.write_protected(tmp_path / "gpu-here")
    assert not ws.write_protected(tmp_path / "torch-here-too.csv")


def test_bug_067_an_archive_leaves_the_private_files_out(tmp_path):
    """Was: `dlnet_archive jobs` zipped jobs/ide.token and jobs/dashboard.json, which no client may
    read, into a file every client may read."""
    import zipfile

    from dlnet import service

    ws = service.Workspace(tmp_path)
    (tmp_path / "jobs" / "ide.token").write_text("secret")
    (tmp_path / "jobs" / "job-1.log").write_text("fine")
    chat = tmp_path / "chats" / "c1"
    chat.mkdir(parents=True)
    (chat / "meta.json").write_text("{}")
    (chat / "messages.jsonl").write_text("{}")
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("not in the workspace")
    (tmp_path / "jobs" / "link.txt").symlink_to(outside)

    def names(folder):
        with zipfile.ZipFile(tmp_path / ws.archive(folder)["path"]) as z:
            return sorted(z.namelist())

    assert names("jobs") == ["jobs/.gitignore", "jobs/job-1.log"]
    assert names("chats") == ["chats/c1/messages.jsonl"]
    assert "jobs/ide.token" in _open_names(service, tmp_path)


def _open_names(service, root):
    """The archive of a server without the sandbox: every client is trusted there."""
    import zipfile

    with zipfile.ZipFile(
        root / service.Workspace(root, sandbox=False).archive("jobs")["path"]
    ) as z:
        return z.namelist()


@pytest.mark.parametrize("out", ["data/t.csv", "runs/r/top1_x/config.yaml", "preds"])
def test_bug_067_predictions_do_not_replace_the_data(tmp_path, monkeypatch, out):
    """Was: `dlnet_predict` with `out` = the data file replaced the data with the predictions; a name
    that does not end in .npy or .csv was reported, but numpy wrote `<name>.npy`."""
    from dlnet import manifest, mcp_tools, service

    pkg = tmp_path / "runs" / "r" / "top1_x"
    pkg.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t.csv").write_text("a,b\n1,2\n")
    for name in ("config.yaml", "model.pt", "predict.py"):
        (pkg / name).write_text("{}")
    monkeypatch.setattr(manifest, "verify", lambda p: None)
    svc = mcp_tools.Service(tmp_path)
    try:
        with pytest.raises(service.ServiceError, match="`out`"):
            svc.call(
                "dlnet_predict", {"package": "runs/r/top1_x", "data": "data/t.csv", "out": out}
            )
    finally:
        svc.close()
    assert (tmp_path / "data" / "t.csv").read_text() == "a,b\n1,2\n"


def test_bug_067_predict_py_names_the_file_it_wrote():
    """Was: `python predict.py --out preds` printed `-> preds` and wrote `preds.npy`."""
    code = Path(export.__file__).read_text(encoding="utf-8")
    assert (
        code.count('a.out += "" if a.out.endswith(".npy") else ".npy"')
        == code.count("np.save(a.out")
        == 2
    )


# ------------------------------------------------ BUG-068: the dashboard showed another state than the run
def _page(name):
    return (Path(export.__file__).parent / "ui" / "js" / name).read_text(encoding="utf-8")


def test_bug_068_the_progress_of_a_regression_run_moves():
    """Was: the page read `best val=` without a sign. The score of a regression is -RMSE, so the bar
    of every regression, forecast and reconstruction run stayed at rung 0."""
    pattern = re.search(r"const b = /(.+)/\.exec\(line\)", _page("pages/run.js")).group(1)
    said = Path(search.__file__).read_text(encoding="utf-8")
    assert (
        "[search] rung {r + 1} ({ep} ep): kept {len(alive)}; best val={jsonsafe.score_text(alive[0]['val0'])}"
        in said
    )
    for best in (-0.4321, 0.95, -12.0, -3.921e-10):
        m = re.search(
            pattern, f"[search] rung 2 (12 ep): kept 3; best val={jsonsafe.score_text(best)}"
        )
        assert m and [float(x) for x in m.groups()] == [2, 12, 3, best]


@pytest.mark.parametrize(
    "text", ["10m", "90s", "300", "1h30m", "1.5h", "2.5m", "400ep", "2H", "m", "10 m", "1h30", "5d", "ep", ""]
)  # fmt: skip
def test_bug_068_the_form_takes_the_budgets_of_the_command(text):
    """Was: 1h30m, 1.5h and 300 were refused in the form, also after "Start again with these settings"."""
    from dlnet import cli_util

    pattern = re.search(r"export const BUDGET_RE = /(.+)/i;", _page("forms.js")).group(1)
    try:
        cli_util.parse_budget_mode(text)
        good = True
    except cli_util.CliError:
        good = False
    assert bool(re.search(pattern, text, re.IGNORECASE)) is good


def test_bug_068_the_reference_row_is_the_one_of_the_verdict():
    """Was: the page showed the best mean over all splits, the verdict compares on the splits of the
    first model; and a reference without a score came first when the scores are negative."""

    def ref(name, val, test):
        return {"name": name, "va": {"score": val}, "te": {"score": test}}

    top = {"val_mean": -0.5, "val_std": 0.0, "test": {"score": -0.6}}
    v = export.verdict(top, [ref("ridge", -0.7, -0.9), ref("forest", -0.8, -0.7)], 100, "regression",
                       "neg_rmse", 100)  # fmt: skip
    assert (v["best_reference"], v["best_reference_val"], v["best_reference_test"]) == (
        "ridge",
        -0.7,
        -0.9,
    )
    page = _page("pages/run.js")
    assert "best_reference_val" in page and "best_reference_test" in page
    assert "(c.val || 0) - (a.val || 0)" not in page


def test_bug_068_the_data_lists_leave_out_what_dlnet_wrote():
    """Was: only runs/ was left out, so a file of jobs/, packs/ or benchmarks/ was offered as data and,
    first in the alphabet, chosen; in a big workspace the listing was full before data/ came."""
    from dlnet.service import Workspace

    own = re.search(r"export const OWN_FOLDERS = \[([^\]]+)\]", _page("forms.js")).group(1)
    assert set(re.findall(r'"(\w+)"', own)) == set(Workspace.WRITE_PROTECTED)
    for page in ("home", "new", "first_run"):
        code = _page(f"pages/{page}.js")
        assert "userFiles()" in code and 'startsWith("runs/")' not in code, page


def test_bug_068_a_form_shows_the_file_it_will_use():
    """Was: "Start again with these settings" filled the form with the absolute path of the old command,
    which is in no list: the form showed the first file and ran the old one. "More options" of Home
    kept the file that was chosen when the page opened."""
    new, home, first = _page("pages/new.js"), _page("pages/home.js"), _page("pages/first_run.js")
    for key in ("data", "gt", "papers"):
        assert re.search(rf"if \(v\.{key}\).*relPath\(", new), key
    draw = home[home.index("function drawData()") : home.index("async function take")]
    assert "more.href" in draw
    assert (
        first.count("onchange = changed") == 3
    )  # another sample, file or target: step 2 is open again


def test_bug_068_the_design_tool_takes_the_budgets_of_the_command(tmp_path):
    """Was: `dlnet_design` (also behind the form of the dashboard) refused 1h30m and 300, and started a
    job that could only fail for 0m."""
    from dlnet import mcp_tools, service

    svc = mcp_tools.Service(tmp_path, max_budget="1h30m")
    try:
        assert svc.max_seconds == 5400 and svc.max_epochs == mcp_tools.MAX_EPOCHS
        for good in ("1h30m", "300", "1.5h", "400ep"):
            svc._check_budget(good)
        with pytest.raises(service.ServiceError, match="over this server's limit"):
            svc._check_budget("1h31m")
        for bad in ("0m", "soon"):
            with pytest.raises(service.ServiceError, match="bad --budget"):
                svc._check_budget(bad)
    finally:
        svc.close()
    assert mcp_tools.Service(tmp_path, max_budget="50EP").max_epochs == 50


# ------------------------------ BUG-069: the dashboard did not know the runs of the MCP server's jobs
def _dashboard(root):
    from dlnet.ui_app import App

    return App(root, 0)


def _job_file(app, n, **kw):
    """The state file of a job, as another server on this workspace writes it."""
    job = {"id": f"job-{n:010d}-abcdef", "kind": "design", "title": "t", "status": "running", "argv": ["x"],
           "created": float(n), "started": float(n), "owner": os.getppid(), **kw}  # fmt: skip
    (app.ws.root / "jobs" / f"{job['id']}.json").write_text(json.dumps(job))
    return job["id"]


def test_bug_069_a_run_of_an_ai_agent_is_shown_as_running(tmp_path):
    """Was: Results knew only the jobs the dashboard started itself. A design that an AI client started
    through the MCP server was "empty" while it ran, and could be moved to the trash."""
    from dlnet import service

    app = _dashboard(tmp_path)
    try:
        for name in ("agent", "unfolded"):
            (tmp_path / "runs" / name).mkdir()
        jid = _job_file(app, 5, out="runs/agent")
        _job_file(app, 6, out="runs/unfolded", kind="cli", status="succeeded")
        (tmp_path / "jobs" / f"{jid}.log").write_text("[search] 9 candidates, rungs=(4, 12)\n")
        rows = {r["name"]: r for r in app.runs()}
        assert rows["agent"]["status"] == "running" and rows["agent"]["job_id"] == jid
        assert "9 candidates" in rows["agent"]["progress"]
        assert rows["unfolded"]["status"] == "succeeded"
        assert app.run_detail("agent")["log"] == ["[search] 9 candidates, rungs=(4, 12)"]
        with pytest.raises(service.ServiceError, match="still running"):
            app.trash("agent")
    finally:
        app.svc.close()


def test_bug_069_a_running_job_never_drops_out_of_the_list(tmp_path):
    """Was: the newest 200 jobs were listed. A long design was missing once 200 newer jobs (the trials of
    a sweep) had been made, and an older log was an "unknown job"."""
    app = _dashboard(tmp_path)
    try:
        old = _job_file(app, 1, status="succeeded")
        runs = _job_file(app, 2)
        for n in range(10, 215):
            _job_file(app, n, status="succeeded")
        listed = [j["job_id"] for j in app.jobs()]
        assert runs in listed and old not in listed and len(listed) == 201
        (tmp_path / "jobs" / f"{old}.log").write_text("hello\n")
        assert app.job_log(old)["text"] == "hello\n"
    finally:
        app.svc.close()


# ----------------------------------------------------- BUG-070: a sweep refused weight decay 0
def test_bug_070_a_sweep_can_try_no_weight_decay():
    """Was: "wd: '0' must be above 0", although `dlnet trials start --wd 0` trains without weight decay
    and "none" is the first value to compare with. A seed below 0 was taken and failed in every trial."""
    from dlnet import service, sweep

    assert sweep.parse_space("wd=0,0.01 seed=0,1") == {"wd": [0.0, 0.01], "seed": [0, 1]}
    for bad, why in (("lr=0", "above 0"), ("batch=0", "above 0"), ("wd=-0.1", "0 or more"),
                     ("seed=-1", "0 or more")):  # fmt: skip
        with pytest.raises(service.ServiceError, match=why):
            sweep.parse_space(bad)


# --------------------- BUG-071: the weights of a new design were held back by the score of the old one
def _finished_trial(root, n, package, val, weights="w"):
    """The folder of a trial that succeeded with the best validation score `val`."""
    tid = f"tr-261225-0000{n:02d}-abcd"
    d = root / "trials" / tid
    (d / "package").mkdir(parents=True)
    (d / "package" / "model.pt").write_text(weights)
    (d / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "val": val}) + "\n")
    (d / "trial.json").write_text(
        json.dumps({"id": tid, "status": "succeeded", "package": package})
    )
    return tid


def test_bug_071_a_design_made_again_gets_its_own_weights(tmp_path):
    """Was: the best score promoted into a package was remembered by the package's path. A design run
    again into the same folder (other data, other split) has new packages without weights; their
    training "did not beat" the score of the old package, so model.pt never came."""
    from dlnet import manifest, service, trials

    t = trials.Trials(service.Workspace(tmp_path))
    pkg = tmp_path / "runs" / "r" / "top1_x"
    pkg.mkdir(parents=True)

    def design(text):
        (pkg / "model.py").write_text(text)
        manifest.seal(pkg)

    design("a = 1\n")
    assert t.promote(_finished_trial(tmp_path, 1, "runs/r/top1_x", 0.9), force=False)["promoted"]
    skipped = t.promote(_finished_trial(tmp_path, 2, "runs/r/top1_x", 0.8, "worse"), force=False)
    assert "does not beat" in skipped["skipped"] and (pkg / "model.pt").read_text() == "w"
    (pkg / "model.pt").unlink()  # the design again, the same network: a package without weights
    assert t.promote(_finished_trial(tmp_path, 3, "runs/r/top1_x", 0.7, "again"), force=False)[
        "promoted"
    ]
    design("a = 2\n")  # another network under the same name, weights trained by hand
    assert t.promote(_finished_trial(tmp_path, 4, "runs/r/top1_x", 0.6, "new"), force=False)[
        "promoted"
    ]
    assert (pkg / "model.pt").read_text() == "new"


# ------------------- BUG-072: the dashboard and the MCP server both started the next trial of a sweep
def test_bug_072_two_servers_do_not_start_the_same_trial(tmp_path):
    """Was: the lock of a sweep, a study and a benchmark held between the threads of one process only.
    The Lab page of the dashboard and the MCP server that runs the sweep both move it on."""
    import threading

    from dlnet import service, study, sweep

    class Slow:  # the trials of one process: a start takes a moment, as copying a package does
        def __init__(self):
            self.ws, self.jobs = service.Workspace(tmp_path), None

        def start(self, *a, **kw):
            time.sleep(0.4)
            made.append(1)
            return {"id": f"tr-{len(made)}", "status": "running"}

        def get(self, tid):
            return {"id": tid, "status": "running", "best_val": None}

    sid = "sw-261225-000000-abcd"
    state = {"id": sid, "status": "running", "backends": ["local"], "local_slots": 1, "data": "data/x.csv",
             "promote_best": False,
             "items": [{"package": "runs/r/p", "hparams": {}, "trial": None, "error": None, "backend": None}]}  # fmt: skip
    (tmp_path / "sweeps" / sid).mkdir(parents=True)
    (tmp_path / "sweeps" / sid / "sweep.json").write_text(json.dumps(state))
    (tmp_path / "studies" / "st").mkdir(parents=True)
    state = {"id": "st", "status": "running", "slots": 1, "data": "data/x.csv", "hparams": {},
             "items": [{"variant": "v", "seed": 0, "trial": None, "error": None, "attempts": 0}]}  # fmt: skip
    (tmp_path / "studies" / "st" / "state.json").write_text(json.dumps(state))
    for made, servers, name in (([], [sweep.Sweeps(Slow()) for _ in range(2)], sid),
                                ([], [study.Studies(Slow()) for _ in range(2)], "st")):  # fmt: skip
        threads = [threading.Thread(target=s.advance, args=(name,)) for s in servers]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert len(made) == 1, name


def test_bug_072_a_trial_of_a_server_that_is_gone_can_be_stopped(tmp_path):
    """Was: "runs in another process: stop it there", also when that process had ended."""
    from dlnet import service, trials

    ws = service.Workspace(tmp_path)
    tid = _finished_trial(tmp_path, 9, "runs/r/p", 0.5)
    job = "job-0000000009-abcdef"
    rec = {"id": tid, "status": "running", "package": "runs/r/p", "job_id": job}
    (tmp_path / "trials" / tid / "trial.json").write_text(json.dumps(rec))
    (tmp_path / "jobs" / f"{job}.json").write_text(json.dumps(
        {"id": job, "kind": "train", "status": "running", "owner": 2**22 + 5, "created": 1.0}))  # fmt: skip
    jobs = service.Jobs(ws, 1)
    try:
        jobs.jobs.clear()  # it was started after this server
        (tmp_path / "jobs" / f"{job}.json").write_text(json.dumps(
            {"id": job, "kind": "train", "status": "running", "owner": 2**22 + 5, "created": 1.0}))  # fmt: skip
        assert trials.Trials(ws, jobs).cancel(tid)["status"] == "lost"
    finally:
        jobs.shutdown()


# ------------------------------------ BUG-073: MATLAB 7.3 files and cubes with NaN had no usable message
def _mat73(path):
    """The first bytes of a file MATLAB writes with `save -v7.3`: scipy sees the version and refuses."""
    head = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Mon Jan  1 00:00:00 2024 HDF5 schema 1.00 ."
    path.write_bytes(
        head.ljust(124) + b"\x00\x02IM" + b"\0" * 384 + b"\x89HDF\r\n\x1a\n" + b"\0" * 2000
    )
    return path


def _mat_readers():
    from dlnet import hsi_sr_data
    from dlnet.toolbox.hsi import io

    return hsi_data.read_mat, hsi_sr_data.read_mat, io.read_mat


@pytest.mark.parametrize("which", [0, 1, 2])
def test_bug_073_a_matlab_73_file_says_how_to_convert_it(tmp_path, monkeypatch, which):
    """Was: a traceback that ends with "Please use HDF reader for matlab v7.3 files"."""
    monkeypatch.setitem(sys.modules, "h5py", None)  # not installed
    with pytest.raises(ValueError, match=r"MATLAB 7\.3.*h5py.*'-v7'"):
        _mat_readers()[which](_mat73(tmp_path / "Houston.mat"))


@pytest.mark.parametrize("which", [0, 1, 2])
def test_bug_073_a_matlab_73_file_is_read_with_h5py(tmp_path, monkeypatch, which):
    """HDF5 keeps the axes of MATLAB in the reverse order; groups and texts are no arrays."""
    from types import SimpleNamespace

    cube = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)

    class File(dict):
        def __init__(self, path, mode):
            assert mode == "r" and str(path).endswith("Houston.mat")
            super().__init__({"cube": cube.T, "gt": np.eye(2, 3).T, "#refs#": SimpleNamespace(),
                              "names": np.array([b"a"], dtype=object)})  # fmt: skip

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    monkeypatch.setitem(sys.modules, "h5py", SimpleNamespace(File=File))
    got = _mat_readers()[which](_mat73(tmp_path / "Houston.mat"))
    assert sorted(got) == ["cube", "gt"] and np.array_equal(got["cube"], cube)


def test_bug_073_other_matlab_files_are_read_as_before(tmp_path):
    from scipy.io import savemat

    cube, gt = np.random.default_rng(0).random((6, 5, 4)), np.arange(30).reshape(6, 5) % 3
    savemat(
        tmp_path / "s.mat", {"a": cube, "b": cube + 1, "gt": gt, "other": gt + 1, "note": "text"}
    )
    got, labels = hsi_data.load(str(tmp_path / "s.mat"), None, "b", "gt")
    assert np.allclose(got, cube + 1) and np.array_equal(labels, gt)
    assert np.allclose(hsi_data.load_cube(str(tmp_path / "s.mat"), "a"), cube)


def test_bug_073_the_three_readers_are_one():
    """hsi_data.py, hsi_sr_data.py and the toolbox module are copied into packages and projects on their
    own, so each has the reader."""
    import inspect

    assert len({inspect.getsource(f) for f in _mat_readers()}) == 1


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_bug_073_a_cube_with_nan_says_where(tmp_path, capsys, bad):
    """Was: "Eigenvalues did not converge. Check that the file is complete and has a header row"."""
    cube, gt = np.ones((40, 40, 6), dtype=np.float32), np.ones((40, 40), dtype=int)
    gt[:, 20:] = 2
    cube[3, 4, 5] = cube[3, 4, 1] = bad
    np.savez(tmp_path / "scene.npz", cube=cube, gt=gt)
    argv = ["design", "--data", str(tmp_path / "scene.npz"), "--plugin", "hsi", "--budget", "1s",
            "--out", str(tmp_path / "o")]  # fmt: skip
    with pytest.raises(CliError) as e:
        cli.main(argv)
    assert e.value.code == EXIT_DATA
    err = capsys.readouterr().err
    assert (
        "2 values that are NaN or infinite in 1 pixel(s), the first at row 3, column 4, band 1"
        in err
    )
    assert "header row" not in err and "labelled rows" not in err and "0 = unlabelled" in err
    np.savez(tmp_path / "scene.npz", cube=cube)
    with pytest.raises(ValueError, match="NaN or infinite"):
        hsi_data.load_cube(str(tmp_path / "scene.npz"))


# ------------------------------------ BUG-074: data nobody can learn from ended in a traceback
def _bad_table(tmp_path, **columns):
    import pandas as pd

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"a": rng.normal(size=60), "b": rng.normal(size=60), "y": np.arange(60) % 2}
    )
    frame = frame.assign(**columns)
    frame.to_csv(tmp_path / "t.csv", index=False)
    return tmp_path / "t.csv"


def _design_says(data, tmp_path, capsys, *more) -> str:
    argv = ["design", "--data", str(data), "--budget", "1ep", "--out", str(tmp_path / "o"), *more]
    with pytest.raises(CliError) as e:
        cli.main(argv)
    assert e.value.code == EXIT_DATA
    return capsys.readouterr().err


def test_bug_074_a_table_with_one_class(tmp_path, capsys):
    """Was: "This solver needs samples of at least 2 classes in the data" under a traceback."""
    err = _design_says(_bad_table(tmp_path, y=0), tmp_path, capsys, "--target", "y")
    assert "every sample has the same label (0)" in err


def test_bug_074_a_target_with_infinite_values(tmp_path, capsys):
    y = np.random.default_rng(1).normal(size=60)
    y[7] = np.inf
    err = _design_says(_bad_table(tmp_path, y=y), tmp_path, capsys, "--target", "y")
    assert "the target has 1 value that is NaN or infinite, the first in sample 8" in err


def test_bug_074_a_table_that_is_only_the_target(tmp_path, capsys):
    """Was: "No objects to concatenate"."""
    (tmp_path / "t.csv").write_text("y\n" + "\n".join(str(i % 2) for i in range(60)) + "\n")
    err = _design_says(tmp_path / "t.csv", tmp_path, capsys, "--target", "y")
    assert "has no column besides the target" in err


@pytest.mark.parametrize("labels", ["regression", "classification"])
def test_bug_074_arrays_with_a_missing_label(tmp_path, capsys, labels):
    """A label that is NaN became a class of its own (classification) or a traceback (regression)."""
    rng = np.random.default_rng(0)
    y = rng.random(60) if labels == "regression" else rng.integers(0, 3, 60).astype(float)
    y[4] = y[9] = np.nan
    np.savez(tmp_path / "d.npz", X=rng.normal(size=(60, 8, 8, 3)), y=y)
    err = _design_says(tmp_path / "d.npz", tmp_path, capsys)
    assert "the target has 2 values that are NaN or infinite, the first in sample 5" in err


def test_bug_074_an_archive_that_cannot_be_read(tmp_path, capsys):
    """A download that broke off, and labels saved as Python objects."""
    (tmp_path / "d.npz").write_bytes(b"PK\x03\x04 broken")
    err = _design_says(tmp_path / "d.npz", tmp_path, capsys)
    assert "is not a complete .npz file" in err and "header row" not in err
    np.savez(
        tmp_path / "d.npz", X=np.ones((60, 8, 8, 3)), y=np.array(["a", "b"] * 30, dtype=object)
    )
    err = _design_says(tmp_path / "d.npz", tmp_path, capsys)
    assert "holds Python objects in the array(s) y" in err and "y.astype(str)" in err
    err = _design_says(tmp_path / "d.npz", tmp_path, capsys, "--plugin", "image_classification")
    assert "Save numbers or text instead of Python objects" in err
    np.savez(tmp_path / "d.npz", X=np.ones((60, 8)), z=np.ones(3))
    with pytest.raises(CliError, match=r"(?s)cannot tell the data type.* X \(60, 8\), z \(3,\)"):
        plugins.route(str(tmp_path / "d.npz"))


@pytest.mark.parametrize("option", ["--cube-key", "--gt-key"])
def test_bug_074_a_key_that_is_not_in_the_scene(tmp_path, capsys, option):
    """Was: KeyError, or IndexError when the key names an array of another shape."""
    gt = np.ones((40, 40), dtype=int)
    gt[:, 20:] = 2
    np.savez(tmp_path / "s.npz", cube=np.random.default_rng(0).random((40, 40, 6)), gt=gt)
    err = _design_says(tmp_path / "s.npz", tmp_path, capsys, "--plugin", "hsi", option, "Pavia")
    assert "no array 'Pavia' in" in err and "it has cube (40, 40, 6), gt (40, 40)" in err
    wrong = "gt" if option == "--cube-key" else "cube"
    err = _design_says(tmp_path / "s.npz", tmp_path, capsys, "--plugin", "hsi", option, wrong)
    assert f"{option} {wrong}" in err and "header row" not in err
    if option == "--cube-key":
        for key, message in (("Pavia", "no array 'Pavia' in"), ("gt", "--cube-key gt")):
            with pytest.raises(ValueError, match=message):
                hsi_data.load_cube(str(tmp_path / "s.npz"), key)


@pytest.mark.parametrize(
    ("value", "message"), [(0, "no labelled pixel"), (3, "only one class (3)")]
)
def test_bug_074_a_ground_truth_without_two_classes(tmp_path, capsys, value, message):
    """Was: "use a smaller --block-size", which cannot help."""
    np.savez(tmp_path / "s.npz", cube=np.random.default_rng(0).random((40, 40, 6)),
             gt=np.full((40, 40), value))  # fmt: skip
    err = _design_says(tmp_path / "s.npz", tmp_path, capsys, "--plugin", "hsi")
    assert message in err and "--block-size" not in err


# ------------------------------------ BUG-075..077: the git functions on names, bytes and choices
NAME = "ghi ch\u00fa th\u00ed nghi\u1ec7m.txt"  # git prints it as "ghi ch\303\272 ..." with quotes


@pytest.fixture
def any_project(monkeypatch):
    """The Git page serves registered projects only; here every folder is one."""
    from dlnet import projects_service

    monkeypatch.setattr(projects_service, "project_path", lambda p: Path(p).resolve())


def _repo(folder):
    import subprocess

    folder.mkdir(parents=True)

    def git(*args, ok=True):
        return subprocess.run(["git", *args], cwd=folder, check=ok, capture_output=True).stdout

    git("init", "-q", "-b", "main")
    for key, value in (
        ("user.name", "t"),
        ("user.email", "t@example.org"),
        ("core.autocrlf", "false"),
    ):
        git("config", key, value)
    (folder / "README.md").write_text("start\n")
    git("add", "-A")
    git("commit", "-qm", "start")
    return folder, git


def _merging(folder, base, ours, theirs):
    """A repository in the middle of a merge: `f` was `base` and both sides changed it (None: deleted)."""
    root, git = _repo(folder)
    f = root / "f"

    def write(content, message):
        f.unlink(missing_ok=True) if content is None else f.write_bytes(content)
        git("add", "-A")
        git("commit", "-qm", message)

    write(base, "base")
    git("switch", "-qc", "side")
    write(theirs, "theirs")
    git("switch", "-q", "main")
    write(ours, "ours")
    git("merge", "side", ok=False)
    return root, f


def test_bug_075_the_check_before_a_push_reads_every_file(tmp_path):
    """A token in a file whose name has a letter outside ASCII passed the check: git quotes such a
    name, no file has the quoted name, and a name without a file was skipped."""
    from dlnet.gitops import check

    root, _ = _repo(tmp_path / "p")
    for name in (NAME, 'odd "name".txt', "plain.txt"):
        (root / name).write_text("ghp_" + "a" * 40)
    found = check.check_project(root)
    assert sorted(e["path"] for e in found["errors"]) == sorted(
        [NAME, 'odd "name".txt', "plain.txt"]
    )
    assert not found["ok"]


def test_bug_075_the_git_page_commits_a_file_with_spaces_and_accents(
    tmp_path, monkeypatch, any_project
):
    """Was: the page listed "ghi ch\\303\\272 ..." with the quotes, and git knew no such file."""
    from dlnet import projects_service as ps
    from dlnet.gitops import branch, repo

    root, git = _repo(tmp_path / "p")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")  # a setting of the user stays
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "somebody")
    names = [NAME, "sp ace.txt", "a -> b.txt"]
    for name in names:
        (root / name).write_text("one\n")
    assert sorted(f["path"] for f in ps.git_state(str(root))["changed"]) == sorted(names)
    made = ps.commit({"path": str(root), "files": names, "message": "notes"})["commit"]
    assert sorted(made["files"]) == sorted(names) and repo.status(root)["clean"]
    assert git("log", "-1", "--format=%an").strip() == b"somebody"
    assert {f["path"] for f in ps.commit_files(str(root), "HEAD")["files"]} == set(names)
    assert set(branch.compare_branches(root, "HEAD~1")["files"]) == set(names)
    git("mv", "sp ace.txt", "new " + NAME)
    assert repo.changed_files(root) == [
        {"path": "new " + NAME, "index": "R", "worktree": " ", "status": "R ", "from": "sp ace.txt"}]  # fmt: skip


def test_bug_075_outputs_with_accents_do_not_make_a_run_dirty(tmp_path):
    """`runinfo.git_state`: a quoted path does not start with "paper/", so the run counted as made from
    uncommitted code and the merge gate refused it."""
    from dlnet.project import runinfo

    root, git = _repo(tmp_path / "p")
    (root / "paper").mkdir()
    (root / "paper" / NAME).write_text("x")
    (root / "paper" / "sp ace.txt").write_text("x")
    assert runinfo.git_state(root)["dirty"] is False
    (root / NAME).write_text("x")
    assert runinfo.git_state(root)["dirty"] is True
    git("mv", "README.md", "paper/README.md")  # a tracked file that leaves the code
    (root / NAME).unlink()
    assert runinfo.git_state(root)["dirty"] is True


@pytest.mark.parametrize(
    ("base", "ours", "theirs"),
    [
        (b"\0base", b"\0ours", b"\0theirs"),  # binary: git leaves ours in the folder, no markers
        (b"base\n", b"ours\n", None),
        (b"base\n", None, b"theirs\n"),
        (b"caf\xe9\r\nbase\r\n", b"caf\xe9\r\nours\r\n", b"caf\xe9\r\ntheirs\r\n"),  # Latin-1, CRLF
    ],
)
@pytest.mark.parametrize("choice", ["mine", "theirs"])
def test_bug_076_a_conflict_ends_with_the_side_that_was_chosen(
    tmp_path, any_project, base, ours, theirs, choice
):
    """Was: `theirs` on a binary file kept ours, a deletion could not be chosen, and a text file was
    written back in another encoding with other line ends."""
    from dlnet import projects_service as ps
    from dlnet.gitops import repo, resolve

    root, f = _merging(tmp_path / "p", base, ours, theirs)
    marked = b"\0" not in base and ours is not None and theirs is not None
    (listed,) = ps.conflicts(str(root))["files"]
    assert listed["path"] == "f" and listed["kind"] == ("text" if marked else "whole")
    assert bool(listed["hunks"]) is marked
    if not marked:
        with pytest.raises(repo.GitError, match="choose mine or theirs"):
            resolve.resolve_file(root, "f", "both")
    done = ps.resolve({"path": str(root), "file": "f", "choice": choice})
    assert done["staged"] and resolve.list_conflicts(root) == []
    want = ours if choice == "mine" else theirs
    assert (f.read_bytes() if f.exists() else None) == want
    resolve.complete_merge(root)
    assert repo.status(root)["clean"] and not repo.status(root)["merging"]


def test_bug_076_a_conflict_fixed_by_hand_is_taken_as_it_is(tmp_path, capsys, any_project):
    from dlnet import projects_service as ps
    from dlnet.gitops import resolve

    root, f = _merging(tmp_path / "p", b"base\n", b"ours\n", b"theirs\n")
    f.write_bytes(b"both of them\n")
    assert ps.conflicts(str(root))["files"][0]["kind"] == "edited"
    resolve.resolve_file(root, "f", "theirs")
    assert f.read_bytes() == b"both of them\n" and resolve.list_conflicts(root) == []
    root, f = _merging(tmp_path / "r", b"base\n", b"ours\n", b"theirs\n")
    f.unlink()  # by hand: nobody needs the file
    assert ps.conflicts(str(root))["files"][0]["hunks"] == []
    ps.resolve({"path": str(root), "file": "f", "choice": "mine"})
    assert not f.exists() and resolve.list_conflicts(root) == []
    root, f = _merging(tmp_path / "q", b"\0a", b"\0b", b"\0c")
    assert cli.main(["git", "resolve", "f", "--repo", str(root)]) == 0
    assert "--choice mine or --choice theirs" in capsys.readouterr().out


def test_bug_076_one_hunk_of_a_file_that_is_not_utf8(tmp_path):
    from dlnet.gitops import resolve

    middle = b"\r\n".join([b"same"] * 9)
    sides = [b"\r\n".join([b"caf\xe9 " + s, middle, b"end " + s]) for s in (b"1", b"2", b"3")]
    root, f = _merging(tmp_path / "p", *sides)
    assert resolve.resolve_hunk(root, "f", 0, "theirs")["remaining_hunks"] == 1
    assert resolve.resolve_hunk(root, "f", 0, "mine")["staged"]
    assert f.read_bytes().rstrip() == b"\r\n".join([b"caf\xe9 3", middle, b"end 2"])


def test_bug_077_only_the_ticked_files_are_committed(tmp_path):
    """Was: a file that was staged before went into the commit although it was not ticked."""
    from dlnet.gitops import commit, repo

    root, git = _repo(tmp_path / "p")
    for name in ("a", "b", "gone", "old"):
        (root / name).write_text(name * 30)
    commit.commit(root, "four", all_files=True)
    for name in ("a", "b"):
        (root / name).write_text("2")
    git("add", "a")
    git("mv", "old", "new")
    (root / "gone").unlink()
    assert commit.commit(root, "ticked", files=["b", "gone", "new"])["files"] == [
        "b",
        "gone",
        "new",
        "old",
    ]
    assert [(f["path"], f["status"]) for f in repo.changed_files(root)] == [("a", "M ")]
    with pytest.raises(repo.GitError, match="nothing staged"):
        commit.commit(root, "none", files=["b"])
    # git commits a merge as a whole
    root, _ = _merging(tmp_path / "q", b"base\n", b"ours\n", b"theirs\n")
    (root / "f").write_bytes(b"done\n")
    repo.run_git(root, ["add", "f"])
    (root / "more").write_text("x")
    assert commit.commit(root, "merge", files=["more"])["files"] == ["f", "more"]
    assert repo.status(root)["clean"]


@pytest.mark.parametrize(
    "content", [b"%s\r\nx\r\n", b"%s\n\x0c\nx\n", b"caf\xe9 %s\nx\n", b"%s\nx"]
)
def test_bug_077_a_hunk_is_reverted_byte_for_byte(tmp_path, any_project, content):
    """Was: "patch does not apply" for a file with Windows line ends or a form feed, a traceback for a
    file that is not UTF-8. The settings of the user (`diff.external`, colours) do not matter."""
    from dlnet import projects_service as ps

    root, git = _repo(tmp_path / "p")
    middle = b"same\n" * 12
    (root / "f").write_bytes(content % b"one" + b"\n" + middle + b"last\n")
    git("add", "-A")
    git("commit", "-qm", "f")
    for key, value in (
        ("diff.external", "false"),
        ("color.ui", "always"),
        ("diff.noprefix", "true"),
    ):
        git("config", key, value)
    (root / "f").write_bytes(content % b"two" + b"\n" + middle + b"Binary files differ\n")
    shown = ps.file_diff(str(root), "f")
    assert len(shown["hunks"]) == 2 and shown["binary"] is False
    ps.revert({"path": str(root), "file": "f", "hunk": 0, "confirm": True})
    assert (root / "f").read_bytes() == content % b"one" + b"\n" + middle + b"Binary files differ\n"


def test_bug_076_every_text_of_the_dashboard_exists():
    """The four buttons that end a conflict showed `git.choice_mine`, the name of a missing text."""
    ui = Path(cli.__file__).parent / "ui"
    texts = json.loads((ui / "i18n" / "en.json").read_text(encoding="utf-8"))
    groups = {key.split(".")[0] for key in texts}
    used = {key for f in ui.rglob("*.js")
            for key in re.findall(r"""["'`]([a-z_]+\.[a-z0-9_]+)["'`]""", f.read_text(encoding="utf-8"))}  # fmt: skip
    known = {key for key in used if key.split(".")[0] in groups}
    assert len(known) > 300
    assert known - set(texts) == {"firstrun.closed"}  # a key of localStorage, not a text


# ------------------------------------ BUG-078: a Colab session could stay alive, results could get lost
def _colab_trial(
    tmp_path, monkeypatch, answer, lines=("[remote] saved: model.pt preprocess.json\n",)
):
    """`dlnet colab run-trial` with a scripted `colab`: `answer(args)` gives (exit code, text)."""
    from dlnet import colab, colab_runner

    d = tmp_path / "trials" / "tr-1"
    (d / "package").mkdir(parents=True)
    (d / "package" / "train.py").write_text("print(1)\n")
    for folder in ("cube", "gt"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "scene.npy").write_text(folder)
    (d / "trial.json").write_text(json.dumps(
        {"id": "tr-1", "data": "cube/scene.npy", "hparams": {"gt": "gt/scene.npy"}}))  # fmt: skip
    calls = []

    def run(args, timeout=60, stdin=""):
        calls.append(args[0])
        code, text = answer(args)
        if args[0] == "download" and code == 0:
            Path(args[-1]).write_text(text)
        return code, text

    class Training:
        stdout = iter(lines)

        def wait(self):
            return 0

    monkeypatch.setattr(colab, "run", run)
    monkeypatch.setattr(colab, "popen", lambda *a, **k: Training())
    monkeypatch.setattr(colab_runner, "RETRY_SECONDS", 0)
    return colab_runner.main(str(d)), calls, d


def test_bug_078_a_session_whose_creation_timed_out_is_stopped(tmp_path, monkeypatch, capsys):
    """Was: `colab new` without an answer for 10 minutes counted as "no session", so a machine that did
    start used compute units until somebody saw it."""
    tried = []

    def answer(args):
        if args[0] == "new":
            return 124, "timed out"
        tried.append(args[0])
        return (0, "stopped") if len(tried) == 3 else (1, "network")

    code, calls, _ = _colab_trial(tmp_path, monkeypatch, answer)
    assert code == 3 and calls == [
        "new",
        "stop",
        "stop",
        "stop",
    ]  # a stop that fails is tried again
    assert "session stopped" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "tries", "says"),
    [
        ("No session named 'dlnet-tr-1'.", 1, "session stopped"),
        ("network", 3, "could not stop the session"),
    ],
)
def test_bug_078_the_end_of_a_session_is_said(tmp_path, monkeypatch, capsys, text, tries, says):
    code, calls, _ = _colab_trial(
        tmp_path, monkeypatch, lambda a: (124, "") if a[0] == "new" else (1, text)
    )
    assert code == 3 and calls.count("stop") == tries and says in capsys.readouterr().out


def test_bug_078_a_cube_and_a_ground_truth_of_the_same_name(tmp_path, monkeypatch):
    """Was: both went into the bundle as data/scene.npy, and the ground truth was read as the cube."""
    import zipfile

    from dlnet import colab_runner

    seen = {}

    def answer(args):
        if args[0] == "upload":
            with zipfile.ZipFile(args[-2]) as z:
                seen.update({n: z.read(n).decode() for n in z.namelist() if n.startswith("data/")})
        return 0, "x"

    code, _, d = _colab_trial(tmp_path, monkeypatch, answer)
    assert code == 0 and seen == {"data/scene.npy": "cube", "data/gt-scene.npy": "gt"}
    _, argv = colab_runner.bundle(d, json.loads((d / "trial.json").read_text()), tmp_path)
    assert argv[argv.index("--gt") + 1] == "/content/trial/data/gt-scene.npy"


def test_bug_078_weights_that_do_not_arrive_are_not_a_success(tmp_path, monkeypatch, capsys):
    """Was: the trial "succeeded" without its weights, and the session that had them was stopped."""
    lost = lambda a: (1, "network") if a[0] == "download" and "model.pt" in a[-2] else (0, "x")
    code, calls, d = _colab_trial(tmp_path, monkeypatch, lost)
    assert code == 5 and "could not fetch model.pt" in capsys.readouterr().out
    assert (d / "metrics.jsonl").exists() and calls[-1] == "stop"
    # a train.py that saves no weights is no failure
    code, _, _ = _colab_trial(
        tmp_path / "b", monkeypatch, lost, lines=("done\n", "[remote] saved: \n")
    )
    assert code == 0


def test_bug_078_the_last_metrics_stay(tmp_path, monkeypatch):
    """Was: the download that runs every 20 s could end after the last one and put the older file back."""
    from dlnet import colab_runner

    started = threading.Event()

    def slow_poller(name, d, stop):
        started.set()
        stop.wait(10)
        time.sleep(0.3)
        (d / "metrics.jsonl").write_text("old")

    monkeypatch.setattr(colab_runner, "_poller", slow_poller)

    def answer(args):
        assert args[0] != "download" or started.wait(10)
        return 0, "last"

    code, _, d = _colab_trial(tmp_path, monkeypatch, answer)
    time.sleep(0.5)
    assert code == 0 and (d / "metrics.jsonl").read_text() == "last"


# ------------------------------------ BUG-079: printed commands and names in a folder with accents
SPACED = "Lu\u1eadn \u00e1n 1"


def test_bug_079_the_commands_of_a_project_can_be_pasted(tmp_path, monkeypatch, capsys):
    """Was: `cd /home/me/Lu\u1eadn \u00e1n 1/pho && ...` without quotes, which the shell splits."""
    import shlex

    monkeypatch.chdir(tmp_path)
    for key, value in (("NAME", "t"), ("EMAIL", "t@example.org")):
        monkeypatch.setenv(f"GIT_AUTHOR_{key}", value)
        monkeypatch.setenv(f"GIT_COMMITTER_{key}", value)
    folder = tmp_path / SPACED
    folder.mkdir()
    assert cli.main(["project", "new", "pho", "--dest", str(folder), "--git"]) == 0
    root = folder / "pho"
    said = capsys.readouterr().out
    assert shlex.split(said.split("next: ")[1])[:3] == ["cd", str(root), "&&"]
    assert cli.main(["exp", "start", "\u0111\u1ed9 \u0111o", "--repo", str(root)]) == 0
    said = capsys.readouterr().out
    wt = root / ".dlnet" / "worktrees" / "E001"
    line = said.split("next: ")[1].split("   (")[0]
    assert shlex.split(line)[:6] == ["dlnet", "chat", "--exp", "E001", "--project", str(root)]
    assert shlex.split(said.split("or: ")[1])[:3] == ["cd", str(wt), "&&"]
    assert "(branch dlnet/exp/E001-do-do)" in said  # the letter d with a stroke is a d
    config = (wt / "configs" / "exp" / "E001.yaml").read_text(encoding="utf-8")
    assert 'hypothesis: "\u0111\u1ed9 \u0111o"' in config  # readable, not \\u0111


def test_bug_079_an_accent_does_not_shorten_a_name():
    from dlnet.project import template

    assert template.package_name("\u0110\u1ec1 t\u00e0i ph\u1ed5") == "de_tai_pho"  # was "t_i_ph"
    with pytest.raises(ValueError, match="cannot make a package name"):
        template.package_name("\u4e00")


# ------------------------------------ BUG-080: two experiments got the same ID
def _git_in(root):
    import subprocess

    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip

    return run


@pytest.fixture
def thesis(tmp_path, monkeypatch):
    """`dlnet project new thesis --git`: `main` committed, `dev` checked out, an empty log."""
    from dlnet.project import template

    for key, value in (("NAME", "t"), ("EMAIL", "t@example.org")):
        monkeypatch.setenv(f"GIT_AUTHOR_{key}", value)
        monkeypatch.setenv(f"GIT_COMMITTER_{key}", value)
    return Path(template.create_project("thesis", tmp_path, git=True)["path"])


def test_bug_080_a_new_experiment_never_takes_the_id_of_a_running_one(thesis):
    """Was: `project exp new` counted the rows of the checked-out log only, and gave E001 again
    while the experiment E001 was running in its worktree: a conflict at the merge."""
    from dlnet import exp
    from dlnet.project import experiments

    first = exp.start(thesis, "an idea")
    assert first["id"] == "E001"
    assert experiments.new_experiment(thesis, "another idea")["id"] == "E002"
    # inside an experiment worktree the count is the same
    assert experiments.new_experiment(first["abs_path"], "from inside")["id"] == "E003"
    (thesis / ".dlnet" / "registry" / "worktrees.json").write_text("{")
    with pytest.raises(ValueError, match="is not valid JSON"):  # a message on the command line
        experiments.new_experiment(thesis, "x")


def test_bug_080_an_experiment_never_takes_an_id_planned_on_another_branch(thesis):
    """Was: `exp start` read the log of main only; a new project is checked out on `dev`, so a
    baseline planned there had the ID that the first experiment got too."""
    from dlnet import exp
    from dlnet.project import experiments

    git = _git_in(thesis)
    assert experiments.new_experiment(thesis, "baseline")["id"] == "E001"
    assert exp.start(thesis, "seen before the commit")["id"] == "E002"
    with pytest.raises(exp.ExpError, match="E001 is in the log of the working copy, not of 'main'.*commit"):  # fmt: skip
        exp.start(thesis, exp_id="E001")
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    git("branch", "other")  # the same row on two branches: the first one is named
    assert exp.start(thesis, "seen after the commit")["id"] == "E003"
    for text in (None, "a second E001"):
        with pytest.raises(exp.ExpError, match="E001 is in the log of dev, not of 'main'.*git merge dev"):  # fmt: skip
            exp.start(thesis, text, "E001")
    git("switch", "-q", "main")
    git("merge", "-q", "dev")
    assert exp.start(thesis, exp_id="E001")["hypothesis"] == "baseline"


def test_bug_080_a_log_that_cannot_be_read_does_not_block_other_branches(thesis):
    from dlnet import exp
    from dlnet.project import experiments, explog

    git = _git_in(thesis)
    (thesis / "experiments" / "LOG.md").write_text("no table\n")
    git("commit", "-q", "-am", "broken on dev")
    assert exp.start(thesis, "main is fine")["id"] == "E001"
    with pytest.raises(explog.LogError):
        experiments.new_experiment(thesis, "here the log is broken")


def test_bug_080_a_project_without_git_counts_its_own_log(tmp_path):
    from dlnet.project import experiments, template

    root = Path(template.create_project("plain", tmp_path)["path"])
    assert [experiments.new_experiment(root, t)["id"] for t in ("a", "b")] == ["E001", "E002"]
    _git_in(root)("init", "-q")  # a repository before its first commit has no branch
    assert experiments.new_experiment(root, "c")["id"] == "E003"


def test_bug_080_a_checkout_without_the_log_still_knows_the_branches(thesis):
    from dlnet.exp import lifecycle
    from dlnet.project import experiments

    experiments.new_experiment(thesis, "baseline")
    git = _git_in(thesis)
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    (thesis / "experiments" / "LOG.md").unlink()
    assert [(p, r["ID"]) for p, r in lifecycle.rows_elsewhere(thesis)] == [("dev", "E001")]


def test_bug_080_no_baseline_says_how_to_land_one(thesis):
    """Was: "Land a baseline first (train it on main, record it in the log)" and no command, also
    when the baseline was finished on `dev` and only had to be merged."""
    from dlnet import exp
    from dlnet.exp import verdict
    from dlnet.project import experiments, explog

    def said():
        with pytest.raises(exp.ExpError, match="no baseline: the log of main") as e:
            verdict.choose_baseline(thesis, exp.log_rows(thesis), "E009", "x", "val_acc", "max")
        return str(e.value)

    assert 'git switch main`, `dlnet project exp new "baseline"`' in said()
    assert "python scripts/train.py" in said()
    log = thesis / "experiments" / "LOG.md"
    experiments.new_experiment(thesis, "baseline")
    explog.update_row(log, "E001", status="done", result="test_acc=0.9")
    assert "E001" not in said()  # not a number that could decide
    explog.update_row(log, "E001", result="val_acc=0.9000; seeds=3")
    assert "E001 is finished in the working copy: commit experiments/LOG.md on main" in said()
    git = _git_in(thesis)
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    assert "E001 is finished on dev: `git switch main`, then `git merge dev`" in said()
    git("switch", "-q", "main")
    git("merge", "-q", "dev")
    found = verdict.choose_baseline(thesis, exp.log_rows(thesis), "E009", "x", "val_acc", "max")
    assert found["id"] == "E001" and found["score"] == 0.9


def test_bug_080_the_scripts_of_a_project_read_seeds_like_dlnet_does(thesis, monkeypatch, capsys):
    """`dlnet exp train --seeds 1,2,3` worked and `scripts/train.py --seeds 1,2,3` was an error."""
    import importlib
    import sys

    monkeypatch.syspath_prepend(str(thesis / "src"))
    try:
        made = importlib.import_module("thesis.cli")
        monkeypatch.setattr(
            "thesis.lib.runinfo.load_config", lambda root, exp_id: {"seeds": [7, 8]}
        )
        parser = made._parser("train.py", "x")
        for typed in (["1,2,3"], ["1", "2", "3"], ["1,", "2,", "3"], ["1,2", "3"]):
            assert made._seeds(parser.parse_args(["E001", "--seeds", *typed])) == [1, 2, 3]
        assert made._seeds(parser.parse_args(["E001"])) == [7, 8]
        for typed in (",", "1;2", "a"):
            with pytest.raises(SystemExit):
                parser.parse_args(["E001", "--seeds", typed])
        assert "--seeds" in capsys.readouterr().err
    finally:
        for name in [n for n in sys.modules if n == "thesis" or n.startswith("thesis.")]:
            del sys.modules[name]


# ------------------------------------ BUG-081: `dlnet exp check E001 | tail` was stopped by `tail`
@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="reads /proc")
def test_bug_081_the_programs_a_command_prints_into_do_not_block_it(tmp_path):
    """Was: `something runs in the worktree (process pid 71: tail -8): stop it first`, for the
    `tail` of the very same command line. An agent pipes nearly every command."""
    import subprocess
    import sys

    say = ("from dlnet.exp.agents import scan_processes as s; import os;"
           "print('\\n'.join(p['command'] for p in s() if p['cwd'] == os.getcwd()))")  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(Path(cli.__file__).parent.parent)}
    work = subprocess.Popen(["sleep", "60"], cwd=tmp_path)  # what really runs there still counts
    try:
        out = subprocess.run(["sh", "-c", '"$0" -c "$1" 2>&1 | tail -n 5 | cat', sys.executable, say],
                             cwd=tmp_path, env=env, capture_output=True, text=True, check=False)  # fmt: skip
    finally:
        work.kill()
        work.wait()
    assert out.stdout.splitlines() == ["sleep 60"]


def test_bug_081_the_readers_of_a_pipe_are_followed_to_its_end(monkeypatch):
    from dlnet.exp import agents

    pipes = {("self", 1): "pipe:[1]", ("self", 2): "", (10, 0): "pipe:[1]", (10, 1): "pipe:[2]",
             (11, 0): "pipe:[2]", (11, 1): "pipe:[1]", (12, 0): "pipe:[9]"}  # fmt: skip
    monkeypatch.setattr(agents, "_pipe", lambda pid, fd: pipes.get((pid, fd), ""))
    assert agents._readers([10, 11, 12, 13]) == {10, 11}
    pipes["self", 1] = ""
    assert agents._readers([10, 11, 12, 13]) == set()


@pytest.mark.parametrize(("command", "idle"), [
    ("tail -f runs/E001/seed-1/metrics.jsonl", True),
    ("/usr/bin/htop", True),
    ("watch -n 5 nvidia-smi", True),
    ("bash train_all.sh top", False),
    ("python -m lab.train tail", False),
])  # fmt: skip
def test_bug_081_a_program_that_only_shows_something_does_not_block(command, idle):
    from dlnet.exp import agents

    assert agents.is_idle(command) is idle


def test_bug_081_an_open_merge_names_the_commands_that_end_it(thesis, capsys):
    from dlnet import exp

    git = _git_in(thesis)
    wt = Path(exp.start(thesis, "an idea")["abs_path"])
    log = Path("experiments") / "LOG.md"
    git("switch", "-q", "main")
    (thesis / log).write_text((wt / log).read_text().replace("an idea", "another"))
    git("commit", "-q", "-am", "the same row, changed")
    assert cli.main(["exp", "update", "E001", "--repo", str(thesis)]) == 1
    said = capsys.readouterr().out
    assert said.count(f"--repo {wt}") == 2 and f"--complete --repo {wt}" in said
    with pytest.raises(exp.ExpError, match=f"git -C {wt} merge --abort"):
        exp.close(thesis, "E001", "clash")


def test_bug_080_close_does_not_overwrite_the_row_of_another_experiment(thesis):
    """A project from before the fix can hold two E001: closing the second one replaced the row
    and the config of the first, the baseline of everything that follows."""
    from dlnet import exp
    from dlnet.project import experiments, explog

    exp.start(thesis, "an idea")
    git = _git_in(thesis)
    git("switch", "-q", "main")
    experiments.new_experiment(thesis, "baseline", exp_id="E001")
    explog.update_row(
        thesis / "experiments" / "LOG.md", "E001", status="done", result="val_acc=0.9"
    )
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    with pytest.raises(exp.ExpError, match="E001 on main is another experiment .'baseline', done."):
        exp.close(thesis, "E001", "no gain")
    assert exp.log_rows(thesis)[0]["hypothesis"] == "baseline"


def test_bug_081_the_note_on_a_chosen_baseline_says_when_it_is_the_best():
    from dlnet.exp import gate

    base = {"id": "E001", "source": "declared", "score": 0.9, "best_id": "E001", "best_score": 0.9}
    part = {"code_notes": [], "baseline": base, "v": None}
    assert gate._notes(part, 1) == [
        "The baseline was chosen (declared): E001 0.9000, which is also the best result on main."
    ]
    base.update(best_id="E002", best_score=0.95)
    assert "not 'better than the project's best'" in gate._notes(part, 1)[0]


# ------------------------------------ BUG-082: a chat was broken after its first turn was stopped
CHAT_ID = "6da7d995-4853-4ecf-b525-b8d059be7116"


@pytest.fixture
def agent_chat(tmp_path):
    from dlnet.chat.store import ChatStore

    (tmp_path / "ws").mkdir()
    store = ChatStore(tmp_path / "ws")
    return store, store.create().uid


def _init_line(session=CHAT_ID):
    return json.dumps({"type": "system", "subtype": "init", "session_id": session, "model": "m"})


def test_bug_082_a_chat_goes_on_after_a_turn_that_failed(agent_chat, tmp_path, monkeypatch):
    """Was: the session id of the CLI was kept only after a good answer. The next message started
    `claude --session-id <same id>` again: `Session ID ... is already in use`, for every message."""
    from chat_fakes import calls, install

    from dlnet.chat import runner

    store, uid = agent_chat
    log = install(tmp_path, monkeypatch, "claude",
                  {"lines": [_init_line()], "stderr": "API Error: 429 rate limit\n", "code": 1},
                  {"fixture": "claude_tool_turn.jsonl"})  # fmt: skip
    first = runner.start_turn(store, uid, "one")
    assert first.wait(60) and first.status == "error"
    assert store.native_session(uid, "claude") == CHAT_ID
    second = runner.start_turn(store, uid, "two")
    assert second.wait(60) and second.status == "done"
    argv = calls(log)[1]["argv"]
    assert argv[argv.index("--resume") + 1] == CHAT_ID


def test_bug_082_a_stopped_first_turn_keeps_its_session(agent_chat, tmp_path, monkeypatch):
    from chat_fakes import install

    from dlnet.chat import runner

    store, uid = agent_chat
    say = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "a"}]}})
    install(tmp_path, monkeypatch, "claude", {"lines": [_init_line(), say], "sleep": 60})
    turn = runner.start_turn(store, uid, "one")
    deadline = time.monotonic() + 30
    while "text" not in [e["type"] for e in store.read_events(uid)[0]]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert runner.cancel_turn(uid) and turn.wait(30) and turn.status == "cancelled"
    assert store.native_session(uid, "claude") == CHAT_ID


def test_bug_082_a_chat_that_was_broken_before_works_again(agent_chat, tmp_path, monkeypatch):
    """The id is not known (an older version threw it away) but the CLI has the session."""
    import uuid

    from chat_fakes import calls, install

    from dlnet.chat import runner

    store, uid = agent_chat
    own = str(uuid.UUID(uid))
    log = install(tmp_path, monkeypatch, "claude",
                  {"stderr": f"Error: Session ID {own} is already in use.\n", "code": 1},
                  {"fixture": "claude_tool_turn.jsonl"})  # fmt: skip
    turn = runner.start_turn(store, uid, "one")
    assert turn.wait(60) and turn.status == "done"
    first, second = (c["argv"] for c in calls(log))
    assert first[first.index("--session-id") + 1] == own
    assert second[second.index("--resume") + 1] == own and "--session-id" not in second


def test_bug_082_what_a_program_prints_is_read_with_a_named_error_rule():
    """`subprocess` decodes with the code page of the system: on Windows an answer with accents was
    garbled, and one byte that does not fit ended the command with a UnicodeDecodeError."""
    import ast

    bad = []
    for f in sorted(Path(cli.__file__).parent.rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") in ("run", "Popen"):
                keys = {k.arg for k in n.keywords}
                if keys & {"text", "encoding"} and "errors" not in keys and None not in keys:
                    bad.append((f.name, n.lineno))
    assert not bad, f"add errors=: {bad}"


# ------------------------------------ BUG-083: MLflow 3 on another machine
class _Mlflow3:
    """What MLflow 3.19 answered on 2026-12-25 (`mlflow server --host 0.0.0.0`, three set-ups)."""

    def __init__(self):
        from fakes import FakeMlflow

        outer = self
        self.hosts, self.root, self.files_status, self.gone = None, "mlflow-artifacts:/", 200, set()

        class Server(FakeMlflow):
            def answer(self, method, path, body, headers):
                if outer.hosts and headers.get("Host") not in outer.hosts:
                    return 403, b"Invalid Host header - possible DNS rebinding attack detected"
                if "/mlflow-artifacts/" in path and outer.files_status != 200:
                    return outer.files_status, {"message": "Artifact serving is disabled."}
                if body and "/mlflow/" in path and json.loads(body).get("run_id") in outer.gone:
                    return 400, {"message": "The run must be in the 'active' state."}
                code, out = super().answer(method, path, body, headers)
                if path.endswith("runs/create"):
                    info = out["run"]["info"]
                    info["artifact_uri"] = f"{outer.root}{info['experiment_id']}/{info['run_id']}/artifacts"  # fmt: skip
                return code, out

        self.server = Server()


@pytest.fixture
def mlflow3(monkeypatch):
    made = _Mlflow3()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", made.server.url)
    yield made
    made.server.close()


def _mlflow_trial(root, name):
    d = root / "trials" / name
    (d / "package").mkdir(parents=True)
    (d / "package" / "config.yaml").write_text('{"lr": 0.1}')
    (d / "trial.json").write_text(json.dumps({"id": name, "name": name, "status": "succeeded"}))
    rows = [{"epoch": 1, "train_loss": 0.5}, {"final": True, "val": {"acc": 0.9}}]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_bug_083_a_name_the_server_does_not_know_is_not_a_wrong_password(mlflow3, tmp_path, capsys):
    """Was: `refused the credentials (HTTP 403)` and `check the token` for a server without one."""
    mlflow3.hosts = ["minipc.lan:5000"]
    host = mlflow3.server.url.removeprefix("http://")
    assert cli.main(["mlflow", "status", "--workspace", str(tmp_path)]) == 1
    said = capsys.readouterr().out
    assert f"--allowed-hosts {host}" in said and "credentials" not in said
    assert "E-MLFLOW-AUTH" not in said
    mlflow3.hosts = None
    assert cli.main(["mlflow", "status", "--workspace", str(tmp_path)]) == 0


@pytest.mark.parametrize("setup", ["no-serve-artifacts", "default-artifact-root"])
def test_bug_083_a_run_ends_also_when_its_files_cannot_be_stored(mlflow3, tmp_path, capsys, setup):
    """Was: one refused file left the run RUNNING for ever, and `dlnet mlflow sync` stopped there at
    each try. With `--default-artifact-root` the files went to a folder that MLflow never shows."""
    if setup == "no-serve-artifacts":
        mlflow3.files_status = 404
    else:
        mlflow3.root = "/srv/mlruns/"
    _mlflow_trial(tmp_path, "tr-1")
    assert cli.main(["mlflow", "sync", "--workspace", str(tmp_path)]) == 0
    said = capsys.readouterr()
    assert "tr-1: run run001 at epoch 1, finished" in said.out
    assert "MLflow has the numbers of this run, not its files" in said.err
    run = mlflow3.server.runs["run001"]
    assert run["status"] == "FINISHED" and mlflow3.server.metric("run001", "val_acc") == [(1, 0.9)]
    assert mlflow3.server.artifacts == {}


def test_bug_083_files_go_where_the_run_keeps_them(mlflow3, tmp_path, monkeypatch):
    from dlnet import mlflow_log

    mlflow3.root = "mlflow-artifacts://minipc.lan:5000/team/"
    d = _mlflow_trial(tmp_path, "tr-1")
    assert cli.main(["mlflow", "sync", "--workspace", str(tmp_path)]) == 0
    assert "team/1/run001/artifacts/config.yaml" in mlflow3.server.artifacts
    # a run of an older version has no `artifacts` in its mlflow.json
    state = json.loads((d / "mlflow.json").read_text())
    del state["artifacts"]
    (d / "mlflow.json").write_text(json.dumps(state))
    (d / "package" / "model.pt").write_bytes(b"w")
    monkeypatch.setenv("DLNET_MLFLOW_MODEL", "1")
    mlflow_log.Tracker(d, mlflow_log.settings(), True, d / "package").model()
    assert mlflow3.server.artifacts["1/run001/artifacts/model.pt"] == b"w"


def test_bug_083_the_weights_are_not_sent_to_a_place_nobody_sees(mlflow3, tmp_path, monkeypatch):
    from dlnet import mlflow_log

    mlflow3.root = "/srv/mlruns/"
    d = _mlflow_trial(tmp_path, "tr-1")
    (d / "package" / "model.pt").write_bytes(b"w")
    monkeypatch.setenv("DLNET_MLFLOW_MODEL", "1")
    t = mlflow_log.Tracker(d, mlflow_log.settings(), False, d / "package")
    t.row({"epoch": 1, "train_loss": 0.5})
    t.model()
    assert mlflow3.server.artifacts == {} and t.error is None


def test_bug_083_one_refused_trial_does_not_stop_the_others(mlflow3, tmp_path, capsys):
    first = _mlflow_trial(tmp_path, "tr-1")
    (first / "mlflow.json").write_text(json.dumps(
        {"uri": mlflow3.server.url, "run_id": "deleted", "experiment_id": "1", "params": True}))  # fmt: skip
    mlflow3.gone.add("deleted")  # someone deleted the run on the MLflow page
    _mlflow_trial(tmp_path, "tr-2")
    assert cli.main(["mlflow", "sync", "--workspace", str(tmp_path)]) == 1
    said = capsys.readouterr().out
    assert "tr-1: not recorded" in said and "'active' state" in said
    assert "tr-2: run run001 at epoch 1, finished" in said


def test_bug_083_the_words_of_a_server_are_shown_when_they_are_words(mlflow3):
    from dlnet import mlflow_log

    cfg = mlflow_log.settings()
    for body, shown in ((b"Payload too large", ": Payload too large"), (b"<html>413</html>", ""),
                        (b'{"error_code": "X"}', ""), (b'["a"]', ""), (b"", "")):  # fmt: skip
        mlflow3.server.answer = lambda *a, body=body: (413, body)
        with pytest.raises(mlflow_log.MlflowError) as e:
            mlflow_log.request(cfg, "GET", "/x")
        assert str(e.value).endswith(f"answered HTTP 413 to GET /x{shown}")

    class Cut:  # the connection broke while the reason was read
        def read(self):
            raise OSError("reset")

    assert mlflow_log._said(Cut()) == ""


def test_bug_083_a_server_that_goes_away_during_the_upload_is_tried_again_later(mlflow3, tmp_path, monkeypatch):  # fmt: skip
    from dlnet import mlflow_log

    d, real = _mlflow_trial(tmp_path, "tr-1"), mlflow_log.upload

    def gone(*a, **k):
        raise mlflow_log.MlflowError("unreachable", "no answer")

    monkeypatch.setattr(mlflow_log, "upload", gone)
    with pytest.raises(CliError, match="no answer"):
        cli.main(["mlflow", "sync", "--workspace", str(tmp_path)])
    assert mlflow3.server.runs["run001"]["status"] == "RUNNING"  # the end is still to come
    monkeypatch.setattr(mlflow_log, "upload", real)
    assert cli.main(["mlflow", "sync", "--workspace", str(tmp_path)]) == 0
    assert mlflow3.server.runs["run001"]["status"] == "FINISHED" and (d / "mlflow.json").exists()


# ------------------------------------ BUG-084: what a chat remembers
def test_bug_084_a_message_with_a_line_separator_is_kept(agent_chat):
    """Text copied from a PDF or a web page often holds U+2028. The chat is stored as one JSON line
    per message, and the reader took that character for the end of the line: the message was gone."""
    store, uid = agent_chat
    text = "one\u2028two\u2029three\x85four"
    store.add_message(uid, "user", text)
    store.add_message(uid, "assistant", "ok")
    assert [m["content"] for m in store.messages(uid)] == [text, "ok"]
    store.append_event(uid, {"type": "text", "text": text})
    assert [e["text"] for e in store.read_events(uid)[0]] == [text]


def test_bug_084_another_agent_does_not_get_the_model_of_the_first(agent_chat, thesis, tmp_path, monkeypatch):  # fmt: skip
    """Was: `dlnet chat --session X --provider codex` ran `codex exec --model haiku`."""
    from chat_fakes import calls, install

    from dlnet import exp

    store, uid = agent_chat
    store.update(uid, provider="claude", model="haiku")
    assert store.update(uid, provider="claude").model == "haiku"
    assert store.update(uid, provider="codex").model == ""
    assert store.update(uid, provider="claude", model="opus").model == "opus"
    ws = ["--workspace", str(store.root.parent)]
    exp.start(thesis, "an idea", agent="claude", model="sonnet")
    log = install(tmp_path, monkeypatch, "codex", {"fixture": "codex_mcp_turn.jsonl"})
    pinned = ["chat", "--exp", "E001", "--project", str(thesis), "--message", "x", *ws]
    assert cli.main([*pinned, "--provider", "codex"]) == 0
    assert "--model" not in calls(log)[0]["argv"]
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    for more in ([], ["--provider", "claude"]):
        assert cli.main([*pinned, *more]) == 0
        argv = calls(log)[-1]["argv"]
        assert argv[argv.index("--model") + 1] == "sonnet"


def test_bug_084_the_provider_command_of_the_loop_drops_the_model(agent_chat, tmp_path, monkeypatch, capsys):  # fmt: skip
    from chat_fakes import calls, install

    store, _ = agent_chat
    log = install(tmp_path, monkeypatch, "codex", {"fixture": "codex_mcp_turn.jsonl"})
    lines = iter(["/provider claude", "/provider codex", "hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.main(["chat", "--model", "haiku", "--workspace", str(store.root.parent)]) == 0
    assert "--model" not in calls(log)[0]["argv"]


def test_bug_084_a_long_answer_is_read_to_its_end(agent_chat, monkeypatch):
    """One read of the event log is 256 KB; after the end of the turn only one more was made."""
    from types import SimpleNamespace

    from dlnet.chat import cli as chat_cli
    from dlnet.chat import store as chat_store

    store, uid = agent_chat
    monkeypatch.setattr(chat_store, "EVENT_CHUNK", 200)
    for n in range(20):
        store.append_event(uid, {"type": "tool_result", "id": str(n), "output": "x" * 100})
    store.append_event(uid, {"type": "done", "status": "done", "text": "the answer"})
    turn = SimpleNamespace(uid=uid, id="t", status="done", events_from=0, wait=lambda s: True)
    events = chat_cli._follow(store, turn, quiet=True)
    assert len(events) == 21 and chat_cli._document(store, turn, events)["text"] == "the answer"


# ------------------------------------ BUG-085: `dlnet gan` ranked networks that were never trained
def _images(path, n=80, size=8, **more):
    rng = np.random.default_rng(0)
    np.savez(path, **{"X": rng.random((n, size, size, 1)).astype("float32"), **more})
    return str(path)


GAN = [
    "gan",
    "--epochs",
    "2",
    "--seeds",
    "2",
    "--candidates",
    "2",
    "--topk",
    "1",
    "--device",
    "cpu",
]


def test_bug_085_a_batch_larger_than_the_training_set_still_trains():
    """Was: 48 training images and a batch of 64 made no step at all, and the untrained generator
    was ranked with the others."""
    from dlnet import gan_run

    cfg = {"width": 16, "gen_c": 32, "zdim": 8, "levels": 1, "batch": 64}
    torch.manual_seed(0)
    G, D = gan_run.build_pair(cfg, 1, 8)
    before = {k: v.clone() for k, v in G.state_dict().items()}
    X = torch.rand(20, 1, 8, 8)
    out = gan_run.train_gan(G, D, X, X, 8, epochs=1, batch=64)
    assert any(not torch.equal(v, before[k]) for k, v in out["state"].items() if "weight" in k)


def test_bug_085_the_same_seed_gives_the_same_gan_and_train_py_repeats_it(tmp_path):
    """Was: the first weights came from an unseeded generator, `train.py` of the package saved the
    last epoch under the score of the best one, and its default seed was not the one of the file."""
    import subprocess
    import sys

    data = _images(tmp_path / "x.npz")
    boards = []
    for name in ("a", "b"):
        torch.rand(len(name) + len(boards))  # another state of the global generator
        assert cli.main([*GAN, "--data", data, "--out", str(tmp_path / name)]) == 0
        boards.append(json.loads((tmp_path / name / "leaderboard.json").read_text()))
    assert boards[0] == boards[1]
    assert {r["cfg"]["batch"] <= 48 for r in boards[0]["top_k"]} == {True}
    package = next((tmp_path / "a").glob("top1_*"))
    made = torch.load(package / "generator.pt", weights_only=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(torch.get_num_threads())}
    ran = subprocess.run([sys.executable, "train.py", "--data", data], cwd=package, env=env,
                         capture_output=True, text=True, check=False)  # fmt: skip
    assert ran.returncode == 0, ran.stderr[-600:]
    again = torch.load(package / "generator.pt", weights_only=True)
    assert all(torch.allclose(again[k].float(), v.float(), atol=1e-4) for k, v in made.items())


def test_bug_085_the_weights_kept_are_the_ones_of_the_best_epoch(monkeypatch):
    from dlnet import gan_data, gan_run

    cfg = {"width": 16, "gen_c": 32, "zdim": 8, "levels": 1, "batch": 16}
    X = torch.rand(20, 1, 8, 8)

    def run(scores, epochs=None):
        torch.manual_seed(0)
        G, D = gan_run.build_pair(cfg, 1, 8)
        left = iter(scores)
        monkeypatch.setattr(gan_data, "mmd2", lambda a, b: next(left))
        out = gan_data.train_gan(G, D, X, X, 8, epochs=len(scores) if epochs is None else epochs)
        assert all(torch.equal(v, out["state"][k]) for k, v in G.state_dict().items())
        return out

    nan = float("nan")
    one, best = run([0.5]), run([0.5, 0.9, 0.7])
    assert best["best_mmd"] == 0.5 and best["curve"] == [0.5, 0.9, 0.7]
    assert all(torch.equal(v, one["state"][k]) for k, v in best["state"].items())
    assert run([nan, 0.3])["best_mmd"] == 0.3 and run([nan])["best_mmd"] == float("inf")
    assert run([], epochs=0)["curve"] == []


def test_bug_085_a_budget_of_epochs_is_not_read_as_seconds(tmp_path):
    """Was: `--budget 4ep` stopped after 4 seconds; the epochs that ran were not in the results."""
    data = _images(tmp_path / "x.npz")
    out = tmp_path / "o"
    assert (
        cli.main([*GAN, "--epochs", "9", "--budget", "12ep", "--data", data, "--out", str(out)])
        == 0
    )
    board = json.loads((out / "leaderboard.json").read_text())
    assert [r["epochs"] for r in board["top_k"]] == [3, 3]  # 12 epochs, 2 networks, 2 seeds
    config = json.loads(next(out.glob("top1_*/config.yaml")).read_text())
    assert config["recipe"] == {"epochs": 3, "seed": board["top_k"][0]["seed"]}


BAD_GAN = {
    "nan": ({"X": np.full((20, 8, 8, 1), np.nan)}, "NaN or infinite", EXIT_DATA),
    "few": ({"X": np.zeros((4, 8, 8, 1))}, "too few images", EXIT_DATA),
    "object": ({"X": np.array([{}, 1], dtype=object)}, "Object arrays", EXIT_DATA),
    "flat": ({"X": np.zeros((20, 8))}, "image data must be", 2),
    "key": ({"Z": np.zeros((20, 8, 8))}, "with the array 'X'", 2),
}
_A, _X = np.eye(4, 6), np.ones((20, 6))
BAD_UNFOLD = {
    "nan": ({"A": _A, "Y": np.full((20, 4), np.nan), "X": _X}, "'Y' has NaN", EXIT_DATA),
    "zero": ({"A": _A * 0, "Y": np.ones((20, 4)), "X": _X}, "'A' holds only zeros", EXIT_DATA),
    "text": ({"A": np.array([["a"]]), "Y": np.ones((20, 1)), "X": _X}, "to float", EXIT_DATA),
    "flat": ({"A": _A, "Y": np.ones((20, 4)), "X": _X[:, 0]}, "do not fit", 2),
}


@pytest.mark.parametrize(("command", "case"), [
    *(("gan", c) for c in BAD_GAN), *(("unfold", c) for c in BAD_UNFOLD),
])  # fmt: skip
def test_bug_085_data_that_cannot_be_used_gets_a_message(tmp_path, capsys, command, case):
    """Was: a traceback, or, for `dlnet unfold` with one NaN, a leaderboard full of `nan`."""
    arrays, words, code = (BAD_GAN if command == "gan" else BAD_UNFOLD)[case]
    np.savez(tmp_path / "x.npz", **arrays)
    with pytest.raises(CliError) as e:
        cli.main([command, "--data", str(tmp_path / "x.npz"), "--out", str(tmp_path / "o")])
    assert e.value.code == code and words in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("command", ["gan", "unfold"])
def test_bug_085_a_file_that_is_no_npz_gets_a_message(tmp_path, capsys, command):
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    (tmp_path / "t.npz").write_bytes(b"PK\x03\x04 broke off")
    for name, words, code in (("t.csv", "array", 2), ("t.npz", "not a complete .npz", EXIT_DATA)):
        with pytest.raises(CliError) as e:
            cli.main([command, "--data", str(tmp_path / name), "--out", str(tmp_path / "o")])
        assert e.value.code == code and words in capsys.readouterr().err


@pytest.mark.parametrize(("options", "words"), [
    (["unfold", "--layers", "4,a"], "--layers '4,a'"),
    (["unfold", "--layers", "0"], "at least 1"),
    (["unfold", "--lr", "-1"], "greater than 0"),
    (["unfold", "--seeds", "0"], "at least 1"),
    (["unfold", "--batch", "0"], "at least 1"),
    (["gan", "--epochs", "0"], "at least 1"),
    (["gan", "--seeds", "0"], "at least 1"),
])  # fmt: skip
def test_bug_085_options_out_of_range_get_a_message(tmp_path, capsys, options, words):
    data = _images(tmp_path / "x.npz")
    with pytest.raises(SystemExit) as e:
        cli.main([*options, "--data", data, "--out", str(tmp_path / "o")])
    assert e.value.code == 2 and words in capsys.readouterr().err


def test_bug_085_the_package_of_unfold_names_the_seed_of_its_weights(tmp_path):
    rng = np.random.default_rng(0)
    A, X = rng.normal(size=(6, 12)) / 3, rng.normal(size=(60, 12)) * (rng.random((60, 12)) < 0.2)
    np.savez(tmp_path / "p.npz", A=A, X=X, Y=X @ A.T)
    out = tmp_path / "o"
    assert cli.main(["unfold", "--data", str(tmp_path / "p.npz"), "--layers", "2", "--epochs", "2",
                     "--seeds", "2", "--seed", "5", "--device", "cpu", "--out", str(out)]) == 0  # fmt: skip
    row = json.loads((out / "leaderboard.json").read_text())["top_k"][0]
    config = json.loads(next(out.glob("top1_*/config.yaml")).read_text())
    assert config["recipe"]["seed"] == row["seed"] and row["seed"] in (5, 6)


# ------------------------------------ BUG-086: `dlnet example run` could not run an opened example
LAB = "tabular/sample_classification"


@pytest.fixture
def lab(tmp_path):
    """An opened example whose script is short (the real one trains for 15 s)."""
    root = tmp_path / "thesis \u0111\u1ec1 t\u00e0i"
    assert cli.main(["example", "open", LAB, "--to", str(root)]) == 0
    (root / "example.py").write_text(
        "import json\nfrom pathlib import Path\nprint('hello')\n"
        "Path('results.json').write_text(json.dumps({'metrics': {}, 'sentence': 'done'}))\n"
    )
    return root


def test_bug_086_an_opened_example_runs(lab, capfd):
    """Was: `example.ipynb` was looked for, which `open` does not copy."""
    capfd.readouterr()
    assert cli.main(["example", "run", str(lab), "--json"]) == 0
    out, err = capfd.readouterr()
    report = json.loads(out)
    assert report["ok"] and report["script"] == str(lab / "example.py") and "hello" in err
    assert json.loads((lab / "results.json").read_text())["sentence"] == "done"
    (lab / "example.py").write_text("raise SystemExit(3)\n")
    assert cli.main(["example", "run", str(lab)]) == 1
    assert "FAILED (exit code 3)" in capfd.readouterr().out


def test_bug_086_the_mcp_tool_runs_the_example_it_copied(tmp_path):
    """Was: `copy`, then `run` failed each time: no notebook in the folder, no Jupyter packages in
    the installed program. The old test had a fake job."""
    from dlnet import mcp_tools

    svc = mcp_tools.Service(workspace=tmp_path / "ws", sandbox=False)
    try:
        folder = svc.call("dlnet_example", {"action": "copy", "example": LAB})["path"]
        (svc.ws.root / folder / "example.py").write_text("print('hello from the lab')\n")
        job = svc.call("dlnet_example", {"action": "run", "path": folder, "wait": 60})
        assert job["ok"] and "hello from the lab" in "\n".join(job["log_tail"])
        (svc.ws.root / "taken").write_text("")
        with pytest.raises(mcp_tools.ServiceError, match="already exists"):
            svc.call("dlnet_example", {"action": "copy", "example": LAB, "slug": "taken"})
    finally:
        svc.close()


def test_bug_086_without_the_jupyter_packages_the_script_runs(lab, monkeypatch, capfd):
    from dlnet.notebook import runner, sync

    def missing(*a, **k):
        raise sync.MissingNotebookExtra("no nbclient here")

    monkeypatch.setattr(runner, "run_notebook", missing)
    (lab / "example.ipynb").write_text('{"nbformat": 4, "cells": []}')
    assert cli.main(["example", "run", str(lab)]) == 0
    out, err = capfd.readouterr()
    assert "example.py: OK" in out and "no nbclient here" in err


def test_bug_086_a_folder_without_an_example_is_named(tmp_path, capsys):
    with pytest.raises(CliError) as e:
        cli.main(["example", "run", str(tmp_path)])
    assert e.value.error_id == "E-FILE-MISSING" and "example.py" in capsys.readouterr().err


def test_bug_086_the_notes_of_a_user_may_be_in_any_language(lab, capsys):
    """`AGENTS.md` of an opened example says to run the check before each commit; a README in
    Vietnamese (or with one French word) failed it: the rule is for the examples of DLNet itself."""
    assert cli.main(["example", "open", LAB, "--to", str(lab.parent / "b")]) == 0
    readme = lab.parent / "b" / "README.md"
    readme.write_text(
        readme.read_text() + "\nK\u1ebft qu\u1ea3 \u0111\u00e3 ki\u1ec3m tra, d\u00e9j\u00e0 vu\n"
    )
    assert cli.main(["example", "check", str(lab.parent / "b")]) == 0


def test_bug_086_open_checks_everything_before_it_copies(tmp_path, capsys):
    """Was: a wrong `--github` left a folder behind, so the corrected command was refused; a file as
    the destination gave a traceback; a name with a colon made `dlnet.project.yaml` no YAML."""
    import yaml

    dest = tmp_path / "lab"
    with pytest.raises(CliError) as e:
        cli.main(["example", "open", LAB, "--to", str(dest), "--github", "my thesis"])
    assert "'create' or 'owner/name'" in capsys.readouterr().err and not dest.exists()
    assert e.value.error_id == "E-GITOPS"
    name = "lu\u1eadn \u00e1n: ph\u1ea7n 1"
    assert cli.main(["example", "open", LAB, "--to", str(dest), "--name", name]) == 0
    text = (dest / "dlnet.project.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text)["name"] == name
    (tmp_path / "file").write_text("")
    with pytest.raises(CliError) as e:
        cli.main(["example", "open", LAB, "--to", str(tmp_path / "file")])
    assert e.value.error_id == "E-EXISTS"


def test_bug_086_a_half_written_results_file_is_a_failed_check(tmp_path):
    from dlnet.notebook import runner

    for text in ('{"metrics": {"acc', "[1, 2]"):
        (tmp_path / "results.json").write_text(text)
        report = runner.collect_results(tmp_path)
        assert not report["ok"] and "results.json" in report["failures"][0]


# ------------------------------------ BUG-087: on Windows a letter outside the code page stopped DLNet
REPO = Path(cli.__file__).parent.parent


def test_bug_087_a_path_in_any_language_can_be_printed_into_a_pipe(tmp_path):
    """Windows gives a pipe (the dashboard, an agent, `> log.txt`) its old code page. Was: `'charmap'
    codec can't encode character` from `dlnet project new "luan an"` with its accents."""
    import subprocess
    import sys

    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    name = "lu\u1eadn \u00e1n"
    ran = subprocess.run([sys.executable, "-m", "dlnet", "project", "new", name], cwd=tmp_path, env=env,
                         capture_output=True, encoding="utf-8", check=False)  # fmt: skip
    assert ran.returncode == 0 and name in ran.stdout, ran.stderr[-600:]


def test_bug_087_the_programs_started_from_dlnet_use_utf8_too(monkeypatch):
    import io
    import sys

    from dlnet import cli_util, handover

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    old = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", old)
    monkeypatch.setattr(sys, "stderr", None)  # a program without a console
    assert handover._child_env()["PYTHONUTF8"] == "1"
    cli_util.utf8_output()
    assert old.encoding == "utf-8" and os.environ["PYTHONUTF8"] == "1"
    spec = (REPO / "packaging" / "dlnet.spec").read_text(encoding="utf-8")
    assert '("X utf8", None, "OPTION")' in spec  # the frozen program does not read PYTHONUTF8


def test_bug_087_every_text_file_names_its_encoding():
    """Was: `report.md`, the caches and the job files were in the code page of Windows: a class or a
    column with a Vietnamese name ended a finished design with an error at its export."""
    import ast

    bad = []
    for f in sorted((REPO / "dlnet").rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call) or any(k.arg in ("encoding", None) for k in n.keywords):
                continue
            name = getattr(n.func, "attr", getattr(n.func, "id", ""))
            modes = [a.value for a in [*n.args[:2], *(k.value for k in n.keywords if k.arg == "mode")]
                     if isinstance(a, ast.Constant) and isinstance(a.value, str)]  # fmt: skip
            text = {"read_text": not n.args, "write_text": len(n.args) == 1,
                    "fdopen": not any("b" in m for m in modes),
                    "open": isinstance(n.func, ast.Name) and not any(m[-1:] == "b" for m in modes)
                    or modes in (["r"], ["w"], ["a"])}  # fmt: skip
            if text.get(name) and f"{f.name}:{ast.unparse(n)}" not in OPENED_AS_BYTES:
                bad.append(f"{f.relative_to(REPO)}:{n.lineno}: {ast.unparse(n)[:80]}")
    assert not bad, f"add encoding=: {bad}"


OPENED_AS_BYTES = ("service.py:open(full, 'wb' if offset == 0 else 'ab')",)


def test_bug_087_a_notebook_whose_data_are_on_another_drive(tmp_path, monkeypatch):
    """Windows has no relative path from `C:` to `D:`: `dlnet notebook` ended with a traceback, and
    a design had no notebook."""
    from dlnet.notebook import baselines

    def two_drives(path, start):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(baselines.os.path, "relpath", two_drives)
    assert baselines._relative(tmp_path / "x.npz", tmp_path) == str(tmp_path / "x.npz")


def test_bug_087_the_predictions_of_a_package_are_a_real_csv(tmp_path):
    """Was: `predict.py --out p.csv` wrote the class names in the code page of the system (an error
    on Windows) and without quotes, so a name with a comma made two columns."""
    import csv
    import subprocess
    import sys

    from dlnet import export

    names = ["soil, dry", 'soil "wet"', "\u0111\u1ea5t tr\u1ed3ng"]
    (tmp_path / "inference.py").write_text(
        f"import numpy as np\nload = lambda *a: (None, None, None)\nprepare_input = lambda *a: [1, 2, 3]\n"
        f"predict = lambda *a, **k: np.array({names!r})\n", encoding="utf-8")  # fmt: skip
    (tmp_path / "predict.py").write_text(export.PREDICT_PY, encoding="utf-8")
    env = {
        **os.environ,
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
    }  # ASCII files
    subprocess.run([sys.executable, "predict.py", "--data", "x", "--out", "p.csv"], cwd=tmp_path,
                   env=env, check=True)  # fmt: skip
    with open(tmp_path / "p.csv", newline="", encoding="utf-8") as f:
        assert [row[0] for row in csv.reader(f)] == names


# ------------------------------------ BUG-088: two plots that no real result could feed
def test_bug_088_the_curves_of_a_training_trial(tmp_path, capsys):
    """Was: a trial folder was refused (no leaderboard.json), a design run has no epochs, and the
    time axis of `budget_vs_score` was the time of each epoch, not their sum."""
    from dlnet.toolbox import plot

    rows = [{"epoch": 1, "val": 0.5, "seconds": 2.0}, {"epoch": 2, "val": None, "seconds": 2.0},
            {"epoch": 3, "val": 0.7, "seconds": 1.5}, {"final": True, "val": {"score": 0.7}}]  # fmt: skip
    for name in ("tr-1", "tr-2"):
        folder = tmp_path / "trials" / name
        folder.mkdir(parents=True)
        lines = [json.dumps(r) for r in rows] + ['{"epoch": 4, "va']  # being written
        (folder / "metrics.jsonl").write_text("\n".join(lines))
    one = plot.render_from_run("budget_vs_score", tmp_path / "trials" / "tr-1").data()
    assert [(s["name"], s["budgets"]) for s in one["series"]] == [("tr-1", [2.0, 5.5])]
    lost = tmp_path / "trials" / "tr-3"
    lost.mkdir()
    (lost / "metrics.jsonl").write_text('{"epoch": 1, "val": null}\n')
    both = plot.render_from_run("learning_curves", tmp_path / "trials").data()
    assert [(s["name"], s["epochs"]) for s in both["series"]] == [
        ("tr-1", [1, 3]),
        ("tr-2", [1, 3]),
    ]
    with pytest.raises(CliError):
        cli.main(["plot", "show", "learning_curves", "--run", str(tmp_path / "none")])
    assert "dlnet trials list" in capsys.readouterr().err


def test_bug_088_a_trial_of_a_table_without_a_target_is_refused_before_it_starts(tmp_path, capsys):
    """Was: `failed (exit code 2; see the log)`; a sweep failed once for each of its trials."""
    package = tmp_path / "runs" / "a" / "top1_mlp"
    package.mkdir(parents=True)
    (package / "config.yaml").write_text(json.dumps({"plugin": "tabular"}))
    (package / "train.py").write_text("# --lr")
    (tmp_path / "d.csv").write_text("a,\u0111\u1ed9 \u1ea9m\n1,2\n", encoding="utf-8")
    command = ["--package", "runs/a/top1_mlp", "--data", "d.csv", "--workspace", str(tmp_path)]
    assert cli.main(["trials", "train", *command]) == 2
    assert "one of: a, \u0111\u1ed9 \u1ea9m" in capsys.readouterr().err
    assert not list(tmp_path.glob("trials/*"))
    assert cli.main(["sweep", "run", *command, "--space", "lr=0.1,0.2"]) == 1
    assert "name it with --target" in "".join(capsys.readouterr())


# ------------------------------------------------------- BUG-089: tables as people save them

import argparse

from dlnet import cli_tools as _cli_tools

_TRAINED = ["num", "flag", "num_b", "cat_1", "cat_2", "cat_x"]


def _table_file(tmp_path, text, name="new.csv", encoding="utf-8"):
    (tmp_path / name).write_text(text, encoding=encoding)
    return str(tmp_path / name)


def _table_like_training(tmp_path):
    rows = [f"{i / 2},{['1', '2', 'x'][i % 3]},{bool(i % 2)},{i},{i % 2}" for i in range(60)]
    data = _table_file(tmp_path, "\n".join(["num,cat,flag,num_b,y", *rows]) + "\n", "train.csv")
    assert core.load_csv(data, "y")[2] == _TRAINED


def test_bug_089_one_bad_cell_does_not_hide_a_numeric_column_of_a_small_file(tmp_path, capsys):
    """predict.py asked the NEW file whether a column is numeric: one `?` in four rows made it text,
    and the model got the training median for every row, without a word."""
    _table_like_training(tmp_path)
    new = _table_file(tmp_path, "num,cat,flag,num_b\n1.5,1,True,3\n?,x,False,4\n2,2,True,5\n")
    got = core.load_features(new, _TRAINED, "y")
    np.testing.assert_array_equal(
        got,
        np.array([[1.5, 1, 3, 1, 0, 0], [np.nan, 0, 4, 0, 0, 1], [2, 1, 5, 0, 1, 0]], "float32"),
    )
    assert "column 'num': 1 value(s) that are not numbers" in capsys.readouterr().out


def test_bug_089_a_category_written_with_digits_stays_a_category(tmp_path, capsys):
    """The classes `1`, `2`, `x` of the training file: a new file with only 1 and 2 was read as
    numbers, so no row had a category at all."""
    _table_like_training(tmp_path)
    new = _table_file(
        tmp_path, "num,cat,flag,num_b\n1.5,1,True,3\n2.0,,False,4\n2.0,2,?,4\n2.0,7,1,4\n"
    )
    got = core.load_features(new, _TRAINED, "y")
    assert got[:, 3:].tolist() == [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]]
    assert got[0, 1] == 1 and got[1, 1] == 0 and np.isnan(got[2, 1]) and got[3, 1] == 1
    assert "column 'cat': the training data did not have ['7']" in capsys.readouterr().out


def test_bug_089_a_missing_column_is_named_and_filled_with_the_median(tmp_path, capsys):
    _table_like_training(tmp_path)
    got = core.load_features(_table_file(tmp_path, "id,num,cat\nan,1.5,1\nbo,2,x\n"), _TRAINED, "y")
    assert np.isnan(got[:, 1:3]).all()  # num_b is not a category of num
    assert got[:, 3:].tolist() == [[1, 0, 0], [0, 0, 1]]
    assert "no column flag, num_b: filled with the training median" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="none of the columns the model was trained on: num, flag"):
        core.load_features(_table_file(tmp_path, "1.5,1\n2,x\n"), _TRAINED, "y")


def test_bug_089_the_longest_column_name_owns_a_category(tmp_path):
    cols = ["city_HN", "city_HP", "city_code_1", "city_code_x"]
    got = core.load_features(_table_file(tmp_path, "city,city_code\nHN,1\nHP,x\n"), cols)
    assert got.tolist() == [[1, 0, 1, 0], [0, 1, 0, 1]]


@pytest.mark.parametrize(
    ("name", "encoding", "text"),
    [
        ("tab.tsv", "utf-8", "a\tb\ty\n1.5\tu\t0\n2.5\tv\t1\n"),
        ("comma.tsv", "utf-8", "a,b,y\n1.5,u,0\n2.5,v,1\n"),
        ("excel.csv", "utf-8-sig", "a;b;y\n1,5;u;0\n2,5;v;1\n"),
        ("point.csv", "utf-8", "a;b;y\n1.5;u;0\n2.5;v;1\n"),
        ("text.csv", "utf-16", "a\tb\ty\n1,5\tu\t0\n2,5\tv\t1\n"),
        ("quoted.csv", "utf-8", '\na,b,"y"\n1.5,u,0\n2.5,v,1\n'),
    ],
)
def test_bug_089_tables_of_a_spreadsheet_are_read(tmp_path, name, encoding, text):
    """`.tsv` was in the help and in the list of formats, and was read as one column; a spreadsheet of
    a country with decimal commas writes `;` and `1,5`."""
    data = _table_file(tmp_path, text, name, encoding)
    X, y, cols = core.load_csv(data, "y")
    assert cols == ["a", "b_u", "b_v"] and y.tolist() == [0, 1]
    assert X.tolist() == [[1.5, 1, 0], [2.5, 0, 1]]
    assert core.load_features(data, cols, "y").tolist() == X.tolist()
    assert _cli_tools._csv_columns(Path(data)) == ["a", "b", "y"]


def test_bug_089_a_bad_cell_among_decimal_commas(tmp_path):
    """pandas gives up the decimal commas of a whole column for one cell that is not a number."""
    rows = [f"{i},5;{'yes' if i % 2 else 'no'};{i % 2}" for i in range(20)]
    data = _table_file(tmp_path, "\n".join(["a;b;y", *rows, "?;no;0"]) + "\n", "excel.csv")
    X, _, cols = core.load_csv(data, "y")
    assert cols == ["a", "b_no", "b_yes"] and X[3, 0] == 3.5 and np.isnan(X[20, 0])
    new = _table_file(tmp_path, "a;b\n?;no\n2,5;yes\nFalse;no\n")
    assert core.load_features(new, cols)[1:].tolist() == [[2.5, 0, 1], [0, 1, 0]]


def test_bug_089_a_target_with_a_cell_that_is_not_a_number(tmp_path):
    """One `?` made a quantity a list of 150 classes: "too few samples (150)"."""
    rows = [f"{i},{'?' if i == 7 else i / 4}" for i in range(40)]
    warned: list = []
    X, y, _ = core.load_csv(_table_file(tmp_path, "\n".join(["a,y", *rows]) + "\n"), "y", warned)
    assert len(X) == len(y) == 39 and y.dtype.kind == "f" and 7 not in X[:, 0]
    assert warned == ["target 'y': 1 row(s) hold ['?'], not a number; they are left out"]
    rows = [f"{i},{'n.a.' if i == 7 else i % 2}" for i in range(40)]
    _, y, _ = core.load_csv(_table_file(tmp_path, "\n".join(["a,y", *rows]) + "\n"), "y", warned)
    assert sorted(set(y)) == ["0", "1", "n.a."] and "read as a class of its own" in warned[1]
    rows = [f"{i},{'yes' if i % 2 else 'no'}" for i in range(40)]
    core.load_csv(_table_file(tmp_path, "\n".join(["a,y", *rows]) + "\n"), "y", warned)
    assert len(warned) == 2


def test_bug_089_the_pack_describes_a_table_as_it_is_read(tmp_path):
    from dlnet import pack

    data = Path(_table_file(tmp_path, "a;b;y\n1,5;u;0\n\n2,5;v;1\n", "excel.csv"))
    info = pack.describe(data)
    assert info["shape"] == {"rows": 2, "columns": ["a", "b", "y"]}
    assert info["load"] == "pandas.read_csv('excel.csv', sep=';', decimal=',')"
    wide = pack.describe(Path(_table_file(tmp_path, "a\ty\n1\t0\n", "u.csv", "utf-16")))
    assert wide["shape"] == {"rows": 1, "columns": ["a", "y"]}
    assert wide["load"] == "pandas.read_csv('u.csv', sep='\\t', encoding='utf-16')"


def test_bug_089_the_dashboard_reads_a_table_like_a_design(tmp_path):
    """The page split the first 8 KB itself: a quoted name with a comma was two columns, the last
    names of a wide table were missing, and it did not offer .tsv files at all."""
    from dlnet import ui_app, ui_routes

    app = ui_app.App(tmp_path, 0)
    wide = ";".join([f"band_{i:030d}" for i in range(2000)] + ['"loss; dry"', "y"])
    row = ";".join(["1,5"] * 2000 + ["u"])
    _table_file(tmp_path, f"{wide}\n{row};3\n{row};4\n{row};4\n{row};\n", "wide.tsv")
    got = ui_routes._GET_ROUTES["/api/table"](app, {"path": "wide.tsv", "column": "y"}, {})
    assert got["columns"][-2:] == ["loss; dry", "y"] and len(got["columns"]) == 2002
    assert got["sample"] == {"rows": 3, "distinct": 2, "sample": ["3", "4"]}
    assert "sample" not in ui_routes._api_table(app, {"path": "wide.tsv"}, {})
    (tmp_path / "a.json").write_text("{}")
    with pytest.raises(ValueError, match="is not a table"):
        ui_routes._api_table(app, {"path": "a.json"}, {})
    assert ".tsv" in ui_app.IMPORTABLE


def test_bug_089_a_table_in_an_old_code_page_says_how_to_save_it(tmp_path):
    (tmp_path / "old.csv").write_bytes("caf\u00e9,y\n1,0\n".encode("cp1252"))
    with pytest.raises(CliError, match="not UTF-8 text: save it as `CSV UTF-8`"):
        _cli_tools._csv_columns(tmp_path / "old.csv")


def test_bug_089_a_missing_target_lists_the_columns_also_for_an_agent(tmp_path):
    """The CLI listed them; the MCP tool `dlnet_profile` only said that a target is needed. A table of
    a spectrometer has thousands: the first and the last are enough."""
    names = [f"b{i}" for i in range(500)] + ["moisture"]
    data = _table_file(tmp_path, ",".join(names) + "\n")
    args = argparse.Namespace(data=data, target=None, task="auto", seed=0)
    with pytest.raises(
        CliError, match=r"columns: b0, .*b29, \.\.\. \(466 more\), b496, .*, moisture; the"
    ):
        plugins.get_plugin("tabular").prepare(args)
    assert _cli_tools.name_some(["a", "b"]) == "a, b"


def test_bug_089_a_tsv_without_rows_is_refused_before_a_trial(tmp_path):
    from dlnet import trials

    empty = Path(_table_file(tmp_path, "a\ty\n", "e.tsv"))
    assert trials._csv_has_no_rows(empty)


# ------------------------------------------- BUG-090: predict.py answers a file that is not right

_THREE = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
_PRE = {
    "image": {"type": "channels", "layout": "image", **_THREE},
    "volume": {"type": "channels", "layout": "volume", "mean": [0.0], "std": [1.0]},
    "series": {"type": "channels", "layout": "timeseries", **_THREE},
    "forecast": {"type": "channels", "layout": "forecast", "lookback": 4, **_THREE},
    "points": {"type": "channels", "layout": "points", **_THREE},
    "graph": {"type": "graph", "features": 3, **_THREE},
    "ids": {"type": "ids", "cards": [8, 8]},
    "char": {"type": "text", "mode": "char", "vocab": ["a"], "max_len": 4},
    "token": {"type": "text", "mode": "ids", "n_vocab": 9, "max_len": 4},
}
_KEY = {"forecast": "series", "points": "points", "ids": "ids", "char": "text", "token": "text"}


def _predict_input(tmp_path, kind, shape=None, **arrays):
    from dlnet import inference

    file = tmp_path / "new.npz"
    np.savez(file, **arrays)
    cfg = {"data": {"shape": shape}} if shape else {}
    return inference.prepare_input({"preprocess": _PRE[kind]}, cfg, str(file))


@pytest.mark.parametrize(
    ("kind", "value", "said"),
    [
        ("image", np.zeros((5, 9, 9, 1)), r"samples \(N, H, W, 3\), got the shape \(5, 9, 9, 1\)"),
        ("image", np.zeros((9, 9, 3)), r"samples \(N, H, W, 3\), got the shape \(9, 9, 3\)"),
        ("image", np.zeros((0, 9, 9, 3)), "must hold numbers, got float64 of shape"),
        ("image", np.full((1, 9, 9, 3), np.nan), "has 243 NaN or infinite"),
        ("volume", np.zeros((5, 9, 9)), r"samples \(N, D, H, W, 1\) or \(N, D, H, W\), got"),
        ("series", np.zeros((5, 24, 1)), r"samples \(N, T, 3\)"),
        ("forecast", np.zeros((9, 1)), r"a series \(T, 3\), got the shape \(9, 1\)"),
        ("forecast", np.array(["a", "b"]), "must hold numbers, got <U1"),
        ("points", np.array([None, 1]), "need a .npz file with the array 'points'"),
        ("ids", np.array([[np.nan, 1.0]]), "has 1 NaN"),
        ("char", np.arange(5), r"an array of strings \(N,\), got the shape \(5,\) of int64"),
        ("char", np.array("one"), "an array of strings"),
        ("token", np.zeros(4, int), r"token ids \(N, L\)"),
    ],
)
def test_bug_090_a_file_the_model_was_not_trained_for_is_refused(
    tmp_path, monkeypatch, kind, value, said
):
    """One channel was spread over the three of the model, one photo was read as twelve, a NaN got
    the first class: a prediction for each, and nothing said."""
    from dlnet import array_data

    monkeypatch.setitem(sys.modules, "array_data", array_data)
    with pytest.raises(SystemExit, match=said):
        _predict_input(tmp_path, kind, **{_KEY.get(kind, "X"): value})


def test_bug_090_graphs_of_another_number_of_nodes_are_refused(tmp_path):
    good = {"X": np.zeros((4, 6, 3)), "A": np.zeros((4, 6, 6))}
    assert _predict_input(tmp_path, "graph", [6, 9], **good).shape == (4, 6, 9)
    assert _predict_input(tmp_path, "graph", **good).shape == (4, 6, 9)
    for bad in ({"X": np.zeros((4, 5, 3)), "A": np.zeros((4, 5, 5))}, {**good, "A": good["A"][:3]}):
        with pytest.raises(SystemExit, match=r"\(N, 6, 3\) with A \(N, 6, 6\), got the shape"):
            _predict_input(tmp_path, "graph", [6, 9], **bad)


def test_bug_090_another_size_is_said_and_a_model_that_cannot_take_it_ends_in_one_line(
    tmp_path, capsys
):
    from dlnet import inference

    X = _predict_input(tmp_path, "image", [3, 9, 9], X=np.zeros((2, 9, 9, 3)))
    assert X.shape == (2, 3, 9, 9) and not capsys.readouterr().out
    X = _predict_input(tmp_path, "image", [3, 9, 9], X=np.zeros((2, 7, 7, 3)))
    assert "the size [7, 7], those of the training [9, 9]" in capsys.readouterr().out
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 81, 2))
    with pytest.raises(SystemExit, match=r"failed on samples of the shape \(3, 7, 7\): .*mat1"):
        inference.predict(model, {"task": "classification", "classes": [0, 1]}, X)


def test_bug_090_files_that_are_no_data_end_in_one_line(tmp_path, monkeypatch):
    from dlnet import hsi_sr_data, inference

    monkeypatch.setitem(sys.modules, "hsi_data", hsi_data)
    monkeypatch.setitem(sys.modules, "hsi_sr_data", hsi_sr_data)
    monkeypatch.setitem(sys.modules, "core", core)
    (tmp_path / "empty.csv").write_text("a,y\n")
    np.save(tmp_path / "bare.npy", np.zeros(3))
    np.savez(tmp_path / "nan.npz", cube=np.full((3, 3, 2), np.nan))
    table = {"type": "table", "columns": ["a"], "target": "y"}

    def read(pre, name, msi=None):
        with pytest.raises(SystemExit) as stop:
            inference.prepare_input({"preprocess": pre}, {}, str(tmp_path / name), msi)
        return str(stop.value)

    assert "lost.npz not found" in read(_PRE["image"], "lost.npz")
    assert "lost.npy not found" in read({"type": "hsi_sr", "fusion": True}, "nan.npz", "lost.npy")
    assert "need a .npz file with the array 'X'" in read(_PRE["image"], "empty.csv")
    assert "need a .npz file" in read(_PRE["image"], "bare.npy")
    assert "a header and no rows" in read(table, "empty.csv")
    assert "NaN or infinite" in read({"type": "hsi"}, "nan.npz")
    assert "NaN or infinite" in read({"type": "hsi_sr"}, "nan.npz")
    assert "unsupported file type" in read({"type": "hsi_sr"}, "empty.csv")
    assert "array 'X' not found (has ['cube'])" in read(_PRE["image"], "nan.npz")
    (tmp_path / "good.csv").write_text("a,y\n1.5,0\n?,1\n")
    stats = {"median": [4.0], "mean": [0.0], "std": [1.0]}
    X = inference.prepare_input({"preprocess": table | stats}, {}, str(tmp_path / "good.csv"))
    assert X.tolist() == [[1.5], [4.0]]


# ------------------------------------------------------- BUG-091: names, silences and old numbers


def test_bug_091_a_vietnamese_name_keeps_its_letters(tmp_path):
    """`M\u1ea1ng c\u1ee7a t\u00f4i` became `m_ng_c_a_t_i`."""
    from dlnet.paper import card
    from dlnet.project import promote

    assert (
        card.slug({"paper": {"name": "M\u1ea1ng c\u1ee7a t\u00f4i: b\u1ea3n 2"}})
        == "mang_cua_toi_ban_2"
    )
    assert promote._slug(tmp_path, "Lu\u1eadn \u00e1n 1") == "luan_an_1"
    old = tmp_path / "notebooks" / "lu_n_n_1"
    old.mkdir(parents=True)
    (old / promote.MARKER).write_text("{}")
    assert (
        promote._slug(tmp_path, "Lu\u1eadn \u00e1n 1") == "lu_n_n_1"
    )  # promoted before: no second one


def test_bug_091_vendor_sync_names_the_script_it_could_not_read(tmp_path, capsys):
    """`up to date (2 files scanned)`, and what the broken script uses was not vendored."""
    (tmp_path / "ok.py").write_text("x = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "broken.py").write_text("from lib import hsi\nhsi.pca(\n")
    (tmp_path / "null.py").write_bytes(b"x = 1\0")
    assert cli.main(["vendor", "sync", "--project", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "up to date (3 files scanned)" in said and said.count("warning: not read") == 2
    assert "src/broken.py: '(' was never closed" in said


def test_bug_091_the_gate_names_the_failed_test_also_with_colours(tmp_path, monkeypatch):
    """FORCE_COLOR (many CIs set it) put colour codes before FAILED, and the message lost the name."""
    from dlnet.exp import gate

    monkeypatch.setenv("FORCE_COLOR", "1")
    (tmp_path / "test_a.py").write_text("def test_no():\n    assert 0\n")
    monkeypatch.setattr(gate, "project_python", lambda *a: ([sys.executable], "test"))
    res = gate._pytest(tmp_path, tmp_path, gate.Options())
    assert "; FAILED test_a.py::test_no" in gate._tests_step(res, 60)["message"]


def test_bug_091_a_usage_window_that_ended_is_unknown(tmp_path, monkeypatch):
    """`95 %` of the 5-hour window stayed on the page until the next Claude turn, days later."""
    from dlnet.chat import usage

    monkeypatch.setattr(usage.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(usage.time, "time", lambda: 1000.0)
    old = {
        "id": "five_hour",
        "label": "",
        "used_percent": 95.0,
        "resets_at": 1500,
        "status": "allowed",
    }
    week = {"id": "seven_day", "label": "", "used_percent": 20.0, "resets_at": 9000, "status": ""}
    first = usage.record_claude_usage(tmp_path, [old, week])
    assert first["status"] == "ok" and first["windows"][0]["used_percent"] == 95.0
    monkeypatch.setattr(usage.time, "time", lambda: 2000.0)
    later = usage.read_claude_usage(tmp_path)
    assert later["status"] == "partial" and later["windows"][1]["used_percent"] == 20.0
    assert (later["windows"][0]["used_percent"], later["windows"][0]["resets_at"]) == (None, None)
    seen = usage.record_claude_usage(tmp_path, [{**old, "used_percent": None, "resets_at": 3000}])
    assert (seen["windows"][0]["used_percent"], seen["windows"][0]["resets_at"]) == (None, 3000)


def _wrapped(tmp_path, monkeypatch, body, dims):
    """The network of `body` (a file of the user) as `dlnet benchmark` builds it."""
    from dlnet import benchmark_wrapper

    (tmp_path / "user_model.py").write_text(f"import torch\nfrom torch import nn\n{body}")
    user = {"file": "mine.py", "callable": "Net", "args": {}}
    (tmp_path / "config.yaml").write_text(json.dumps({"arch": {"user": user}}))
    monkeypatch.setattr(benchmark_wrapper, "HERE", tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    arch = {"input": {"dims": dims}} if dims else {}
    return benchmark_wrapper.build_model(arch, 3, 2)


def test_bug_091_a_benchmark_takes_a_network_with_lazy_layers(tmp_path, monkeypatch):
    """The refusal was a traceback of `count_params`, and it called the network `m0`."""
    lazy = (
        "class Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
        "        self.head = nn.LazyLinear(2)\n    def forward(self, x):\n        return self.head(x.flatten(1))\n"
    )
    net = _wrapped(tmp_path, monkeypatch, lazy, [3, 4, 4])
    assert net.training and [p.numel() for p in net.parameters()] == [96, 2]
    net = _wrapped(tmp_path, monkeypatch, lazy, None)  # a table: in_dim columns
    assert [p.numel() for p in net.parameters()] == [6, 2]
    broken = lazy.replace("x.flatten(1)", "x.no_such()")
    with pytest.raises(Exception, match=r"lazy layers .* of shape \[2, 3, 4, 4\]: AttributeError"):
        _wrapped(tmp_path, monkeypatch, broken, [3, 4, 4])


def test_bug_091_the_benchmark_check_calls_a_network_by_its_name(tmp_path, monkeypatch):
    import subprocess

    from dlnet import benchmark_model
    from dlnet.service import ServiceError

    (tmp_path / "pkg").mkdir()
    done = subprocess.CompletedProcess([], 1, "", "UserError: mine.py has no `Net`")
    monkeypatch.setattr(benchmark_model, "_run", lambda *a, **k: done)
    with pytest.raises(ServiceError, match="^mine.py:Net: mine.py has no"):
        benchmark_model.preflight(tmp_path / "pkg", tmp_path / "d.npz", {}, name="mine.py:Net")


# -------------------------------- BUG-092: packages after an update, and classes nobody can learn


def test_bug_092_the_notebook_leaves_an_old_package_that_can_be_trained(tmp_path):
    """After `dlnet update`, `dlnet notebook RUN` put the new core.py into the packages and kept their
    manifest: from then on every trial, sweep, study and pack refused them as modified."""
    from dlnet import manifest, notebook

    for name in ("top1_a", "top2_b", "top3_c"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.yaml").write_text("{}")
        (tmp_path / name / "core.py").write_text("# an older core.py\n")
        manifest.seal(tmp_path / name)
    (tmp_path / "top2_b" / "config.yaml").write_text('{"lr": 1}')  # edited by hand: stays refused
    (tmp_path / "top3_c" / "core.py").write_bytes(Path(core.__file__).read_bytes())
    manifest.seal(tmp_path / "top3_c")
    assert notebook.refresh_support(tmp_path, lambda text: None) == 2
    assert manifest.problems(tmp_path / "top1_a") == manifest.problems(tmp_path / "top3_c") == []
    assert "config.yaml was modified" in manifest.problems(tmp_path / "top2_b")


def test_bug_092_a_class_that_a_part_of_the_split_lacks_is_said(tmp_path):
    """One sample of a class goes to the test set: no network can predict it, and nothing said so."""
    from dlnet import leakage

    rows = [f"{i},{'rare' if i == 5 else 'two' if i in (8, 9) else 'ab'[i % 2]}" for i in range(60)]
    data = _table_file(tmp_path, "\n".join(["x,y", *rows]) + "\n")
    X, y, _ = core.load_csv(data, "y")
    d = leakage.check(core.prepare(X, y, "classification"))
    [said] = [w for w in d["warnings"] if "every part of the split" in w]
    assert "2 class(es)" in said and "rare 0/0/1, two 1/0/1" in said
    assert leakage.classes_outside(core.prepare(X[10:], y[10:], "classification")) == {}
    assert leakage.classes_outside(core.prepare(X, X[:, 0], "regression")) == {}
    parts = {"ytr": np.array([0, 1]), "yva": np.array([0, 1]), "yte": np.array([0, 0])}
    lacks = {"task": "classification", "split_mode": "block", **parts}
    assert leakage.classes_outside(lacks) == {"1": (1, 1, 0)}
    assert "a smaller --block-size or another --seed" in leakage.check(lacks)["warnings"][-1]


# -------------------------------- BUG-093: arrays in the layout of PyTorch, and one-hot targets


@pytest.mark.parametrize(
    ("plugin", "shape", "said"),
    [
        ("image_classification", (30, 1, 8, 8), r"is \(N, 1, 8, 8\) .* \(N, H, W, C\): 8 channels"),
        ("image_classification", (30, 3, 8, 12), r"X\.transpose\(0, 2, 3, 1\)$"),
        ("timeseries", (30, 4, 16), r"\(N, T, C\): 16 channels.* X\.transpose\(0, 2, 1\)$"),
        ("volume", (30, 1, 6, 6, 6), r"\(N, D, H, W, C\): 6 ch.*transpose\(0, 2, 3, 4, 1\)$"),
        ("image_classification", (30, 8, 8, 3), None),
        ("image_classification", (30, 3, 3, 20), None),  # patches of a hyperspectral cube
        ("image_classification", (30, 8, 12, 3), None),
        ("timeseries", (30, 16, 4), None),
    ],
)
def test_bug_093_channels_first_is_asked_about(tmp_path, capsys, plugin, shape, said):
    """MNIST as (N, 1, 28, 28) was read as images of 1 x 28 pixels with 28 channels: it trained, the
    score was poor, and nothing told why."""
    rng = np.random.default_rng(0)
    file = tmp_path / "d.npz"
    np.savez(file, X=rng.normal(size=shape).astype("float32"), y=np.arange(shape[0]) % 2)
    args = argparse.Namespace(data=str(file), x_key="X", y_key="y", task="auto", seed=0,
                              group_key=None)  # fmt: skip
    d = plugins.get_plugin(plugin).prepare(args)
    notes = [w for w in d.get("warnings", []) if "channels come first" in w]
    if said is None:
        assert not notes
    else:
        assert re.search(said, notes[0]) and notes[0] in capsys.readouterr().out


def test_bug_093_one_hot_targets_are_asked_about():
    one_hot = np.eye(3)[np.arange(12) % 3]
    assert "argmax" in core.task_note(one_hot, core.detect_task(one_hot))
    one_hot[0, :2] = 1
    assert core.task_note(one_hot, core.detect_task(one_hot)) is None


def test_bug_093_rows_of_numbers_say_which_plugin_reads_them(tmp_path):
    np.savez(tmp_path / "d.npz", X=np.zeros((30, 200)), y=np.arange(30) % 2)
    with pytest.raises(
        CliError, match=r"X \(30, 200\) is a list of rows: .* --plugin timeseries, a table"
    ):
        plugins.route(str(tmp_path / "d.npz"))
    np.savez(tmp_path / "e.npz", y=np.arange(30) % 2)
    with pytest.raises(CliError, match=r"with one of the .*|Arrays in the file: y \(30,\)"):
        plugins.route(str(tmp_path / "e.npz"))


def test_bug_093_a_binary_signal_is_not_a_leak():
    """Eight values of 0 and 1 repeat by chance: every window "started inside a training window"."""
    from dlnet import leakage

    rng = np.random.default_rng(0)
    parts = {k: (rng.random((40, 1, 64)) > 0.5).astype("float32") for k in ("Xtr", "Xva", "Xte")}
    assert leakage.window_overlap(parts) == (0, 80)


def test_bug_093_an_agent_gets_the_warnings_of_the_profile(tmp_path):
    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws")
    (tmp_path / "ws" / "data").mkdir(parents=True, exist_ok=True)
    np.savez(
        tmp_path / "ws" / "data" / "d.npz",
        X=np.random.default_rng(0).normal(size=(40, 1, 8, 8)),
        y=np.arange(40) % 2,
    )
    out = svc.tool_profile({"data": "data/d.npz"}, None, None)
    assert "channels come first" in out["warnings"][0]


def test_bug_093_images_with_a_side_of_one_pixel_have_an_edge_density():
    from dlnet.datacard import edge_density

    step = np.zeros((1, 1, 1, 40))  # one spectrum kept as an image, one jump in it
    step[..., 20:] = 1.0
    assert edge_density(step) == pytest.approx(2 / 40)
    assert edge_density(step.transpose(0, 1, 3, 2)) == pytest.approx(2 / 40)
    assert edge_density(np.ones((2, 1, 1, 1))) == 0.0


# ------------------------------------------------------------------ BUG-094: sweeps


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ((["runs/a"], "amp=maybe"), "auto, off, bf16, fp16"),
        ((["runs/a"], "lr=0.1", "random", 0), "at least 1"),
        ((["runs/nope"], "lr=0.1"), "runs/nope"),
    ],
)
def test_bug_094_a_sweep_that_cannot_run_is_refused_when_it_is_planned(tmp_path, args, says):
    from dlnet import service, sweep, trials

    (tmp_path / "runs" / "a").mkdir(parents=True)
    s = sweep.Sweeps(trials.Trials(service.Workspace(tmp_path), None, None))
    with pytest.raises(service.ServiceError, match=says):
        s.plan(*args)
    assert len(s.plan(["runs/a"], "lr=0.1,0.1,1e-1")) == 1  # the same value three times
    assert s.plan(["runs/a"], "amp=off")[0]["hparams"] == {"amp": "off"}


def test_bug_094_the_progress_of_a_sweep_is_one_line_per_change(tmp_path, monkeypatch, capsys):
    from dlnet import cli, sweep, sweep_cli

    now = {"t": 0.0}
    monkeypatch.setattr(sweep_cli.time, "sleep", lambda s: now.update(t=now["t"] + s))
    monkeypatch.setattr(sweep_cli.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(sweep_cli, "text", lambda s: "the end")

    def state(self, sid=None):
        done = min(2, int(now["t"] // 90))
        return {
            "id": "sw-1",
            "total": 2,
            "done": done,
            "status": "done" if done == 2 else "running",
        }

    monkeypatch.setattr(sweep.Sweeps, "start", lambda self, *a, **k: state(self))
    monkeypatch.setattr(sweep.Sweeps, "get", state)
    argv = ["sweep", "run", "--package", "p", "--data", "d.csv", "--workspace", str(tmp_path)]
    assert sweep_cli.run(cli.build_parser().parse_args(argv)) == 0
    # 180 seconds: a line at each change, and one a minute between two changes
    assert capsys.readouterr().out.split("\n")[1:-2] == [
        "  0/2 done", "  0/2 done", "  1/2 done", "  1/2 done", "  2/2 done"
    ]  # fmt: skip


def test_bug_094_the_last_epochs_of_a_training_are_printed(tmp_path, capsys):
    from dlnet import trials_cli

    class Trials:  # the training writes its last epoch and ends right after the first look at it
        looks = 0

        def path(self, tid):
            return tmp_path

        def get(self, tid):
            self.looks += 1
            row = {"epoch": self.looks, "train_loss": 0.5, "val": 0.9, "lr": 0.1, "seconds": 1.0}
            with (tmp_path / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            return {"status": "running" if self.looks == 1 else "succeeded"}

    trials_cli.follow(Trials(), "tr-1")
    assert [ln.split()[1] for ln in capsys.readouterr().out.splitlines()] == ["1", "2"]


@pytest.mark.parametrize("grid", ["nan", "0.1,nan", "inf", "0"])
def test_bug_094_a_learning_rate_grid_holds_numbers_above_zero(grid):
    from dlnet import benchmark_cli, service

    with pytest.raises(service.ServiceError, match="above 0"):
        benchmark_cli._grid(grid)


# ------------------------------------------- BUG-095: columns that never change in training rows


def _bug_095_table(tmp_path):
    """A table whose rare category and whose other pressure are only in validation and test rows."""
    from dlnet import core

    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = 2 * x + rng.normal(size=100) * 0.1
    tr, va, te = core.stratified_split(y, "regression", 0)
    kind = np.where(np.arange(100) % 2, "a", "b").astype(object)
    pressure = np.full(100, 101325.0)
    for part in (va, te):
        kind[part[0]], pressure[part[1]] = "rare", 99000.0
    path = tmp_path / "d.csv"
    rows = [f"{a},{b},{c},{d}" for a, b, c, d in zip(x, kind, pressure, y, strict=True)]
    path.write_text("x,kind,pressure,y\n" + "\n".join(rows) + "\n")
    return path, tr


def test_bug_095_a_table_column_that_never_changes_in_training_rows_is_left_out(tmp_path):
    from dlnet import core

    path, tr = _bug_095_table(tmp_path)
    X, y, names = core.load_csv(str(path), "y")
    d = core.prepare(X, y, "regression", 0)
    # an input of a million before: one such row ruined the score of every network
    assert max(float(d[k].abs().max()) for k in ("Xtr", "Xva", "Xte")) < 10
    j = [names.index("kind_rare"), names.index("pressure")]
    assert float(d["Xva"][:, j].abs().max()) < 1e-6
    keep = names.index("x")  # the other columns are scaled as before
    sd = d["preprocess"]["std"][keep]
    assert sd == pytest.approx(X[tr][:, keep].std() + 1e-6)


def test_bug_095_predict_says_which_columns_it_leaves_out(tmp_path, monkeypatch, capsys):
    from dlnet import core, inference

    path, _ = _bug_095_table(tmp_path)
    X, y, names = core.load_csv(str(path), "y")
    pre = core.prepare(X, y, "regression", 0)["preprocess"] | {"columns": names, "target": "y"}
    monkeypatch.setitem(sys.modules, "core", core)
    new = tmp_path / "new.csv"
    new.write_text("x,kind,pressure\n0.5,rare,99000\n0.1,a,101325\n")
    out = inference.prepare_input({"preprocess": pre}, {}, str(new))
    assert float(out.abs().max()) < 10
    said = capsys.readouterr().out
    assert "pressure, kind_rare" in said and "never changed in the training rows" in said
    # a package made by an older version has 1e-6 there: its training rows gave a 0 too
    j = names.index("pressure")
    old = pre | {
        "std": np.where(pre["std"] == core.LEFT_OUT, np.float32(1e-6), pre["std"]).tolist()
    }
    assert float(inference.prepare_input({"preprocess": old}, {}, str(new))[:, j].abs().max()) == 0
    capsys.readouterr()
    new.write_text("x,kind,pressure\n0.5,b,101325\n")
    inference.prepare_input({"preprocess": pre}, {}, str(new))
    assert "never changed" not in capsys.readouterr().out


def test_bug_095_a_channel_that_never_changes_in_training_keeps_its_unit():
    from dlnet import array_data, core

    x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float32)
    assert core.spread(x).tolist() == pytest.approx([0.816497 + 1e-6, 1.0])
    assert core.spread(x, axis=0, keepdims=True).shape == (1, 2)
    t = np.arange(400)
    # a sensor that was stuck during the training segment
    s = np.stack([np.sin(t / 5), np.where(t < 300, 7.0, 8.0)], axis=1).astype(np.float32)
    d = array_data.build_forecast(s, 16, 4, 0)
    assert max(float(d[k].abs().max()) for k in ("Xva", "Xte", "yva", "yte")) < 10
    X = np.random.default_rng(0).normal(size=(60, 8, 8, 2)).astype(np.float32)
    y = np.arange(60) % 2
    va = core.stratified_split(y, "classification", 0)[1]
    X[..., 1] = 3.0
    X[va[0], ..., 1] = 4.0
    d = array_data.build(X, y, "image", "classification", 0)
    assert float(d["Xva"].abs().max()) < 10


def test_bug_095_a_cube_with_few_training_pixels_has_no_component_of_noise():
    from dlnet import hsi_data

    rng = np.random.default_rng(0)
    cube = rng.normal(size=(12, 12, 40)).astype(np.float32)
    cube[..., 7] = 0.0  # a dead band
    gt = np.zeros((12, 12), dtype=int)
    gt[:3, :6], gt[6:9, :6] = 1, 2
    d = hsi_data.build(cube, gt, split="pixel", patch=1, pca=30, frac=(0.5, 0.2, 0.3))
    n = d["info"]["n_train"]
    assert n < 30  # fewer training pixels than components: the last one was rounding noise
    assert d["in_dim"] == n - 1
    assert max(float(np.abs(d["Xnp"][k]).max()) for k in ("tr", "va", "te")) < 50
    cube[gt == 0, 7] = 5.0  # the dead band is alive outside the labelled pixels
    d = hsi_data.build(cube, gt, split="pixel", patch=3, pca=0, frac=(0.5, 0.2, 0.3))
    assert float(d["Xte"].cube.abs().max()) < 50
    # training pixels that are all the same have one direction: nothing
    flat = np.ones((12, 12, 40), dtype=np.float32)
    assert hsi_data.build(flat, gt, split="pixel", patch=1, frac=(0.5, 0.2, 0.3))["in_dim"] == 1


def test_bug_095_the_predictors_and_the_project_template_use_the_same_rule(tmp_path):
    from dlnet import dse, surrogate
    from dlnet.project import skeleton

    rows = [{"phi": [3.0], "candidates": [{"x": [float(i), 1.0], "val": i / 9} for i in range(9)]}]
    s = surrogate.Surrogate(members=1, steps=2).fit(rows)
    assert s.sd[1:].tolist() == [
        1.0,
        1.0,
    ]  # one-value features: 1e-6 made any other value a million
    cfgs = [{"family": "mlp", "lr": 0.001 * (i + 1), "wd": 0.01, "params": 100} for i in range(4)]
    e = dse.PathEnsemble(members=1, layers=1, epochs=1).fit(cfgs, [0.1, 0.2, 0.3, 0.4])
    assert float(e.sd.min()) > 1e-5
    text = Path(skeleton.__file__).read_text(encoding="utf-8")
    assert "np.ptp(rows, axis=0) == 0] = 1.0" in text


# ------------------------------------------------ BUG-096: columns and targets in small units


def test_bug_096_a_column_in_a_small_unit_is_as_visible_as_any_other():
    from dlnet import core

    x = np.random.default_rng(0).normal(size=(200, 3))
    y = x[:, 0].astype(np.float32)
    plain = core.prepare(x.astype(np.float32), y, "regression", 0)
    small = core.prepare((x * [1e-9, 1e-5, 1.0]).astype(np.float32), y * 1e-9, "regression", 0)
    # behind the 1e-6 of the divisor the first column had a deviation of 0.001 instead of 1
    assert torch.allclose(plain["Xva"], small["Xva"], atol=2e-3)
    assert torch.allclose(plain["yva"], small["yva"], atol=2e-3)
    ordinary = x.astype(np.float32)
    exact = ordinary.std(0, dtype=np.float64) + 1e-6  # summed in float64 since BUG-143
    assert core.spread(ordinary).tolist() == exact.astype(np.float32).tolist()  # bit for bit
    noise = np.full((100, 1), 0.1, dtype=np.float32)
    noise[::2] = np.nextafter(np.float32(0.1), np.float32(1))  # rounding noise is not a signal
    assert core.spread(noise).tolist() == [1.0]


def test_bug_096_scores_of_a_small_unit_are_shown_and_the_unit_is_asked_about():
    from dlnet import core, jsonsafe

    assert [jsonsafe.score_text(v) for v in (0.91234, 0.0, -3.14159e-9)] == [
        "0.9123",
        "0.0000",
        "-3.142e-09",
    ]
    assert [jsonsafe.tidy(v) for v in (0.912345, 0.0, 3.14159e-9)] == [0.91234, 0.0, 3.142e-9]
    note = core.target_note
    assert note({"y_std": None}) is None and note({"y_mean": 0.0, "y_std": 2.0}) is None
    assert "smaller unit" in note({"y_mean": [0.0, 1e-9], "y_std": [2e-9, 1e-9]})
    assert "last digits" in note({"y_mean": -1e5, "y_std": 0.01})


def test_bug_096_a_few_levels_of_a_small_quantity_are_not_classes():
    from dlnet import core

    levels = np.tile(np.arange(1, 6) * 1e-9, 20)
    assert core.detect_task(levels) == "regression"
    assert core.detect_task(np.tile([0.0, 1.0, 2.0], 9)) == "classification"


def test_bug_096_a_column_of_large_numbers_with_small_changes_is_named(tmp_path):
    from dlnet import core

    path = tmp_path / "t.csv"
    rows = "".join(f"{1700000000 + 30 * i},{i % 7},{i * 0.5}\n" for i in range(40))
    path.write_text("time,k,y\n" + rows)
    said: list = []
    core.load_csv(str(path), "y", said)
    named = [w for w in said if "last digits" in w]
    assert len(named) == 1 and named[0].startswith("column 'time' only changes")


def test_bug_096_a_design_shows_the_note_and_the_scores(tmp_path, capsys):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 2))
    rows = "".join(f"{a},{b},{(2 * a - b) * 1e-9}\n" for a, b in x)
    (tmp_path / "f.csv").write_text("a,b,farad\n" + rows)
    argv = [
        "design",
        "--data",
        str(tmp_path / "f.csv"),
        "--target",
        "farad",
        "--budget",
        "1ep",
        "--topk",
        "1",
    ]
    cli.main([*argv, "--out", str(tmp_path / "o"), "--device", "cpu"])
    out = "".join(capsys.readouterr())
    assert "[load] the target changes by about 2e-09" in out
    assert re.search(r"\[reference\] ridge +val=-\d\.\d{3}e-\d\d", out)
    top = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"][0]
    assert 0 < top["test"]["rmse"] < 1e-6 and top["val_mean"] < 0


# --------------------------- BUG-097: messages of a package script run by the installed program


def test_bug_097_run_script_shows_the_message_a_script_ends_with(tmp_path, capfd):
    (tmp_path / "s.py").write_text("import sys\nsys.exit('new.npz: 3 values are NaN')\n")
    assert cli.main(["run-script", str(tmp_path / "s.py")]) == 1
    assert capfd.readouterr().err == "new.npz: 3 values are NaN\n"
    (tmp_path / "s.py").write_text("import sys\nsys.exit()\n")
    assert cli.main(["run-script", str(tmp_path / "s.py")]) == 0
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize(
    ("content", "says"), [(b"PK\x03\x04\xff\xfe\x00" * 40, "UTF-8"), (b"", "No columns")]
)
def test_bug_097_predict_refuses_a_file_that_is_no_table_in_one_line(
    tmp_path, monkeypatch, content, says
):
    from dlnet import inference

    monkeypatch.setitem(sys.modules, "core", core)
    new = tmp_path / "new.csv"
    new.write_bytes(content)
    pre = {"type": "table", "columns": ["a"], "median": [0.0], "mean": [0.0], "std": [1.0]}
    with pytest.raises(SystemExit) as e:
        inference.prepare_input({"preprocess": pre}, {}, str(new))
    assert says in str(e.value) and str(e.value).count(str(new)) == 1


# --------------------------- BUG-098..102: sandbox & UI write-protection security fixes


def test_bug_098_sandbox_refuses_client_writable_package_execution(tmp_path):
    """Was: sandboxed MCP executed packages from client-writable folders (data/) without write_protected check."""
    from dlnet import mcp_tools, service, trials

    pkg = tmp_path / "data" / "p"
    pkg.mkdir(parents=True)
    (pkg / "config.yaml").write_text("{}\n")
    (pkg / "model.pt").write_text("x")
    (pkg / "train.py").write_text("print('x')\n")
    (pkg / "predict.py").write_text("print('x')\n")
    svc = mcp_tools.Service(tmp_path, sandbox=True)
    with pytest.raises(service.ServiceError) as e:
        svc._package("data/p", execute=True)
    assert e.value.error_id == "E-PATH-REFUSED"
    with pytest.raises(service.ServiceError) as e2:
        svc.tool_export({"package": "data/p", "data": "data/p/config.yaml"}, None, None)
    assert e2.value.error_id == "E-PATH-REFUSED"
    with pytest.raises(service.ServiceError) as e3:
        svc.tool_predict({"package": "data/p", "data": "data/p/config.yaml"}, None, None)
    assert e3.value.error_id == "E-PATH-REFUSED"
    ws = service.Workspace(tmp_path, sandbox=True)
    tr = trials.Trials(ws, service.Jobs(ws, 1))
    with pytest.raises(service.ServiceError) as e4:
        tr.start("data/p", "data/p/config.yaml", {}, "local")
    assert e4.value.error_id == "E-PATH-REFUSED"
    tr.jobs.shutdown()


def test_bug_099_sandbox_refuses_client_modified_example_run(tmp_path):
    """Was: sandboxed dlnet_example(action='run') executed arbitrary client-written example.py or code notebooks.

    Updated for BUG-274/275 (2.19.2): the per-suffix hash guard `_check_shipped_example` was
    replaced by `catalog.shipped_example_for` + running a server-made copy, so this test now pins
    the refusal of a client-written example through `_example_run` instead of the removed helper."""
    from dlnet import mcp_tools, service

    svc = mcp_tools.Service(tmp_path, sandbox=True)
    try:
        d = tmp_path / "data" / "ex"
        d.mkdir(parents=True)
        (d / "example.py").write_text("print('rce')\n")  # not a shipped example
        with pytest.raises(service.ServiceError) as e:
            svc._example_run({"path": "data/ex"}, None, None)
        assert e.value.error_id == "E-PATH-REFUSED"
        # a client-written notebook that is not a shipped example is refused too
        (d / "example.py").unlink()
        (d / "example.ipynb").write_text(
            json.dumps({"cells": [{"cell_type": "code", "source": ["1+1"]}], "nbformat": 4})
        )
        with pytest.raises(service.ServiceError) as e2:
            svc._example_run({"path": "data/ex"}, None, None)
        assert e2.value.error_id == "E-PATH-REFUSED"
    finally:
        svc.close()


def test_bug_100_sandbox_refuses_client_writable_pack_target(tmp_path):
    """Was: dlnet_pack(action='build') passed target directly without ws.path or write_protected check."""
    from dlnet import mcp_tools, service

    pwn = tmp_path / "data" / "pwn"
    pwn.mkdir(parents=True)
    (pwn / "leaderboard.json").write_text('{"top_k": []}')
    svc = mcp_tools.Service(tmp_path, sandbox=True)
    with pytest.raises(service.ServiceError) as e:
        svc.tool_pack({"action": "build", "target": "data/pwn", "out": "packs/pwn"}, None, None)
    assert e.value.error_id == "E-PATH-REFUSED"
    # write-protected path target (runs/r1) is accepted
    r1 = tmp_path / "runs" / "r1"
    r1.mkdir(parents=True)
    svc.jobs.submit = lambda *a, **kw: {"ok": True}
    svc._wait = lambda job, *a: job
    assert svc.tool_pack(
        {"action": "build", "target": "runs/r1", "out": "packs/r1"}, None, None
    ) == {"ok": True}


def test_bug_101_sandbox_refuses_client_writable_benchmark_against(tmp_path):
    """Was: dlnet_benchmark checked write_protected on model but not on against packages."""
    import types

    from dlnet import benchmark, mcp_tools, service

    mod = tmp_path / "models"
    mod.mkdir()
    (mod / "m.py").write_text("import torch.nn as nn\nclass Net(nn.Module):\n pass\n")
    fake = tmp_path / "data" / "fake_pkg"
    fake.mkdir(parents=True)
    (fake / "config.yaml").write_text("{}\n")
    (fake / "train.py").write_text("print('rce')\n")
    (tmp_path / "data" / "d.csv").write_text("a,y\n1,0\n")
    svc = mcp_tools.Service(tmp_path, sandbox=True)
    with pytest.raises(service.ServiceError) as e:
        svc.tool_benchmark(
            {
                "action": "check",
                "model": ["models/m.py:Net"],
                "against": ["data/fake_pkg"],
                "data": "data/d.csv",
            },
            None,
            None,
        )
    assert e.value.error_id == "E-PATH-REFUSED"
    ws = service.Workspace(tmp_path, sandbox=True)
    bm = benchmark.Benchmarks(types.SimpleNamespace(ws=ws))
    with pytest.raises(service.ServiceError) as e2:
        bm._package(fake)
    assert e2.value.error_id == "E-PATH-REFUSED"
    # non-sandbox allows unsealed baseline outside runs/
    ws_ns = service.Workspace(tmp_path, sandbox=False)
    bm_ns = benchmark.Benchmarks(types.SimpleNamespace(ws=ws_ns))
    pkgs, _ = bm_ns.baselines(["data/fake_pkg"])
    assert len(pkgs) == 1
    svc_ns = mcp_tools.Service(tmp_path, sandbox=False)
    svc_ns.benchmarks.check = lambda *a, **kw: [{"ok": True}]
    assert svc_ns.tool_benchmark(
        {
            "action": "check",
            "model": ["models/m.py:Net"],
            "against": ["data/fake_pkg"],
            "data": "data/d.csv",
        },
        None,
        None,
    ) == {"checks": [{"ok": True}]}


def test_bug_102_ui_put_rejects_dotdot_escape_from_data(tmp_path):
    """Was: UI PUT /files/data/../models/x.py checked raw rel.startswith('data/') before resolving '..'."""
    import threading
    import urllib.error
    import urllib.request

    from dlnet import ui_server

    srv = ui_server.make_server(tmp_path, port=0)
    app = srv.app
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/files/data/..%2Fmodels/injected.py",
            data=b"print(1)\n",
            method="PUT",
            headers={"X-DLNet-Token": app.token, "Content-Length": "9"},
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
        assert not (tmp_path / "models" / "injected.py").exists()
    finally:
        srv.shutdown()
        srv.server_close()


# --------------------------- BUG-103..110: Core ML, data leakage & inference fixes


def test_bug_103_gan_data_scales_using_train_split_only(tmp_path):
    """Was: gan_data.load computed min/max over the full array before splitting, leaking test extrema."""
    from dlnet import gan_data

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 8, 8, 1)).astype(np.float32)
    perm = np.random.default_rng(0).permutation(10)
    X_mod = X.copy()
    X_mod[perm[8]] = 1000.0
    p1, p2 = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(p1, X=X)
    np.savez(p2, X=X_mod)
    d1, d2 = gan_data.load(str(p1), seed=0), gan_data.load(str(p2), seed=0)
    assert torch.allclose(d1["train"], d2["train"])


def test_bug_104_nan_predictions_and_scores_never_win_ranking():
    """Was: anomaly_metrics returned 0.5 on NaN, evaluate ignored NaN logits, and objectives.order let NaN win."""
    import math

    from dlnet import objectives

    m = core.anomaly_metrics(np.array([0, 0, 1, 1]), [np.nan] * 4)
    assert math.isnan(m["auroc"]) and math.isnan(m["score"])

    # Trainer.evaluate with a NaN-producing model returns NaN score
    class NanNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return torch.full((len(x), 2), float("nan"))

    data = {
        "Xtr": torch.zeros(4, 2),
        "ytr": torch.zeros(4, dtype=torch.long),
        "Xva": torch.zeros(4, 2),
        "yva": torch.zeros(4, dtype=torch.long),
        "y_raw": {"va": np.array([0, 0, 1, 1])},
        "task": "classification",
        "primary": "accuracy",
    }
    tr = core.Trainer(NanNet(), data, lr=1e-3, wd=0.0, batch=4, device="cpu")
    ev = tr.evaluate("va")
    assert math.isnan(ev["score"]) and tr.last_pred is None
    # objectives.order and pareto_front rank NaN last and exclude from front
    entries = [({"params": 1000}, float("nan")), ({"params": 2000}, 0.95), ({"params": 500}, 0.90)]
    for obj in ("accuracy", "params", "flops", "balanced", "pareto"):
        ord_ = objectives.order(entries, objective=obj)
        assert ord_[-1] == 0, (obj, ord_)
    assert 0 not in objectives.pareto_front(entries)
    assert not objectives.dominates((float("nan"), 1.0), (0.5, 2.0))
    assert objectives.dominates((0.5, 2.0), (float("nan"), 1.0))


def test_bug_105_and_106_array_data_finish_and_forecast_spread():
    """Was: array_data._finish crashed on multilabel and multi-output regression; build_forecast used std+1e-6."""
    from dlnet import array_data

    X = np.random.default_rng(0).standard_normal((20, 8, 3)).astype(np.float32)
    ym = np.random.default_rng(0).integers(0, 2, (20, 3))
    dm = array_data.build_points(X, ym, "multilabel", seed=0)
    assert dm["out_dim"] == 3 and dm["primary"] == "f1_macro"
    yr = np.random.default_rng(0).standard_normal((20, 3)).astype(np.float32)
    dr = array_data.build_points(X, yr, "regression", seed=0)
    assert dr["out_dim"] == 3 and dr["y_std"].shape == (3,)
    s = (np.sin(np.linspace(0, 20, 200)) * 1e-9).astype(np.float32)
    df = array_data.build_forecast(s, lookback=8, horizon=4, seed=0)
    assert df["y_std"] < 1e-8 and abs(float(df["ytr"].std()) - 1.0) < 0.2


def test_bug_107_and_108_datacard_and_profile_tiny_datasets():
    """Was: image_card checked class counts before subsampling; twonn crashed on n_train < 3."""
    import math

    from dlnet import datacard, profile

    X = np.random.default_rng(0).standard_normal((1500, 3, 16, 16)).astype(np.float32)
    y = np.zeros(1500, dtype=np.int64)
    y[:3] = 1
    c = datacard.image_card(
        {"Xtr": torch.from_numpy(X), "y_raw": {"tr": y}, "task": "classification"}, seed=1
    )
    assert not any(isinstance(v, float) and math.isnan(v) for v in c.values())
    assert math.isnan(profile.twonn_intrinsic_dim(np.zeros((2, 3), dtype=np.float32)))


def test_bug_109_sampling_noise_and_compare_diffusion_alignment(monkeypatch):
    """Was: sampling_noise returned 0 for auroc/f1_macro; compare_diffusion misaligned failed runs."""
    import time
    import types

    from dlnet import objectives, search

    for m in ("auroc", "f1_macro", "average_precision"):
        assert search.sampling_noise(0.85, m, 100) > 0
        assert m in objectives.BOUNDED
    calls = {"n": 0}

    def fake_eval_runs(cfg, folds, build_fn, epochs, n_runs, deadline, **kw):
        calls["n"] += 1
        ran = kw.get("ran")

        def row(psnr, sam=2.0):
            return {"psnr": psnr, "ssim": 0.9, "sam": sam, "ergas": 1.0, "rmse": 0.1}

        if calls["n"] == 1:
            if ran is not None:
                ran.extend([1, 2])
            return [30.0, 31.0], [row(30.0), row(31.0)], 1.0, 0
        if ran is not None:
            ran.extend([0, 1, 2])
        return [20.0, 29.0, 30.0], [row(20.0, 3.0), row(29.0), row(30.0)], 1.0, 0

    monkeypatch.setattr(search, "eval_runs", fake_eval_runs)
    monkeypatch.setattr(
        search,
        "_new_trainer",
        lambda *a, **kw: types.SimpleNamespace(
            probe_epoch_seconds=lambda: 0.01, epochs_done=0, eval_cost=lambda *_: 0.01
        ),
    )
    folds = [{"yva": torch.zeros(4), "yte": torch.zeros(4)}]
    results = [
        {"cfg": {"family": "base"}, "epochs": 2, "val_mean": 29.0},
        {"cfg": {"family": "diff", "diffusion": {"steps": 4}}, "epochs": 2, "val_mean": 30.0},
    ]
    res = search.compare_diffusion(
        results, [], folds, None, time.time() + 60, runs=3, log=lambda *_: None
    )
    assert res["runs"] == 2 and abs(res["paired_test_psnr"]["diff"] - 1.0) < 1e-6


def test_bug_110_inference_graph_checks_feature_count_before_norm(tmp_path):
    """Was: graph prepare_input normalized before checking Xn.shape[2] == f, crashing or broadcasting 1->f."""
    from dlnet import inference

    p = tmp_path / "g.npz"
    meta = {"preprocess": {"type": "graph", "features": 4, "mean": [0.0] * 4, "std": [1.0] * 4}}
    cfg = {"data": {"shape": [5, 4]}}
    for cols in (3, 1):
        np.savez(p, X=np.ones((2, 5, cols), np.float32), A=np.zeros((2, 5, 5), np.float32))
        with pytest.raises(SystemExit) as e:
            inference.prepare_input(meta, cfg, str(p))
        assert f"have {cols} columns" in str(e.value)


# --------------------------- BUG-111..115: Pack, Private & Benchmark wrapper fixes


def test_bug_111_to_115_pack_private_cli_and_benchmark_wrapper(tmp_path):
    """Was: pack_verify crashed on <user> in name, find_files fallback dead, win JSON path leaked, pack_cli uncaught, _arguments collided."""
    import types

    from dlnet import benchmark_wrapper as bw
    from dlnet import pack, pack_cli, pack_private, service

    # BUG-112: renamed single file fallback works even when bases is non-empty
    f = tmp_path / "iris_v1.csv"
    f.write_text("x,y\n1,0\n")
    found = pack.find_files({"data": "iris.csv"}, [f], [tmp_path / "missing"])
    assert found["data"] == f.resolve()
    # BUG-113: Windows path escaped in JSON is scrubbed and detected
    priv = pack_private.Private()
    priv.add(r"C:\Users\win\work", "<home>")
    j = json.dumps({"path": r"C:\Users\win\work\data.csv"})
    assert "<home>" in priv.clean(j, ".json") and "Users" not in priv.clean(j, ".json")
    # BUG-114: pack_cli converts BadZipFile and PackError to ServiceError
    bad = tmp_path / "bad.txt"
    bad.write_text("not a zip")
    for target in (str(bad), str(tmp_path)):
        ns = types.SimpleNamespace(
            targets=["verify", target], data=None, quick=True, device="cpu", report=None, json=False
        )
        with pytest.raises(service.ServiceError):
            pack_cli.run(ns)

    # BUG-115: _arguments passes POSITIONAL_OR_KEYWORD as kwargs so --model-arg at pos 0 does not collide
    class Net(torch.nn.Module):
        def __init__(self, width, in_features, out_features):
            super().__init__()
            self.fc = torch.nn.Linear(in_features, out_features)

    orig = bw._user
    bw._user = lambda: {"args": {"width": 64}, "callable": "m.py:Net"}
    try:
        pos, kw = bw._arguments(Net, 4, 2, (4,))
        net = Net(*pos, **kw)
        assert net.fc.in_features == 4 and net.fc.out_features == 2

        class PosNet(torch.nn.Module):
            def __init__(self, a, b, /):
                super().__init__()
                self.fc = torch.nn.Linear(a, b)

        bw._user = lambda: {"args": {}, "callable": "m.py:PosNet"}
        pos2, kw2 = bw._arguments(PosNet, 4, 2, (4,))
        assert pos2 == [4, 2] and kw2 == {}
    finally:
        bw._user = orig


# --------------------------- BUG-116..120: Sweep, GPU env & concurrency fixes


def test_bug_116_sweep_readonly_and_deleted_trial(tmp_path):
    """Was: sweep list/show advanced running sweeps and killed trials; deleting a trial broke sweep list/show."""
    from dlnet import colab, service, sweep, trials

    ws = service.Workspace(tmp_path)
    jobs = service.Jobs(ws, 1)
    sw = sweep.Sweeps(trials.Trials(ws, jobs, colab.ColabService(ws.root)))
    sd = sw.dir / "sw-261227-000000-abcd"
    sd.mkdir(parents=True)
    (sd / "sweep.json").write_text(
        json.dumps(
            {
                "id": "sw-261227-000000-abcd",
                "title": "t",
                "created": 0,
                "status": "running",
                "backends": ["local"],
                "mode": "grid",
                "packages": ["runs/r/p"],
                "data": "data/d.csv",
                "local_slots": 1,
                "promote_best": False,
                "items": [
                    {
                        "package": "runs/r/p",
                        "hparams": {},
                        "trial": "tr-261227-000000-dead",
                        "backend": "local",
                        "error": None,
                    },
                    {
                        "package": "runs/r/p",
                        "hparams": {"lr": 0.01},
                        "trial": None,
                        "backend": None,
                        "error": None,
                    },
                ],
            }
        )
    )
    try:
        g = sw.get("sw-261227-000000-abcd", advance=False)
        assert g["items"][0]["status"] == "deleted" and g["items"][1]["status"] == "pending"
        assert len(sw.listing(advance=False)) == 1
    finally:
        jobs.shutdown()


def test_bug_117_and_118_gpuenv_broken_python_and_envsetup_verify(tmp_path, monkeypatch):
    """Was: gpuenv skipped rebuild when bin/python was missing; envsetup wrote marker before verification."""
    import shutil
    import types

    from dlnet import envsetup, gpuenv

    d = tmp_path / "gpu"
    d.mkdir()
    (d / gpuenv.MARKER).write_text('{"dlnet": "2.19.0"}')
    # gpuenv rebuilds when bin/python is absent even though marker recorded venv step
    rebuilt = []
    monkeypatch.setattr(gpuenv, "env_dir", lambda: d)
    monkeypatch.setattr(
        envsetup, "scan", lambda: {"kind": "cuda", "gpus": [{"name": "RTX"}], "torch": "2.15.0"}
    )
    monkeypatch.setattr(
        envsetup,
        "plan",
        lambda sc, *a, **kw: {
            "gpu_wheel": True,
            "wheel": "cu134",
            "torch": "2.15.0",
            "index": "https://x",
            "reason": "ok",
        },
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda *_: types.SimpleNamespace(free=50 * 1024**3))
    monkeypatch.setattr(gpuenv, "wheel_spec", lambda *_: "dlnet")
    monkeypatch.setattr(
        gpuenv,
        "_step",
        lambda name, cmd, log: (
            rebuilt.append(name) or (_ for _ in ()).throw(envsetup.EnvError("stop"))
        ),
    )
    with pytest.raises(envsetup.EnvError, match="stop"):
        gpuenv.setup(check=False)
    assert rebuilt == ["venv"]

    # envsetup does not write MARKER when _matmul fails
    tdir = tmp_path / "env"
    monkeypatch.setattr(envsetup, "installed_program", lambda: False)
    monkeypatch.setattr(envsetup, "env_dir", lambda: tdir)
    monkeypatch.setattr(
        envsetup,
        "probe_torch",
        lambda *a, **kw: {"available": True, "version": "2.15.0+cu134", "devices": ["RTX"]},
    )
    monkeypatch.setattr(envsetup, "_already_good", lambda *a, **kw: False)
    monkeypatch.setattr(envsetup, "_run", lambda *a, **kw: (0, "ok"))
    monkeypatch.setattr(envsetup, "_matmul", lambda *a, **kw: False)
    with pytest.raises(envsetup.EnvError, match="matrix product"):
        envsetup.setup(check=False)
    assert not (tdir / envsetup.MARKER).exists()


def test_bug_119_and_120_concurrent_ui_state_and_codex_toml(tmp_path, monkeypatch):
    """Was: save_state raced on fixed .tmp; _toml_without missed commented header and standalone subtable."""
    import threading

    from dlnet import mcp_clients, ui_state

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "ui.json"))
    errs = []

    def worker(i):
        try:
            for j in range(10):
                ui_state.save_state({"i": i, "j": j})
        except OSError as e:
            errs.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs and json.loads((tmp_path / "ui.json").read_text())

    toml = '[other]\na = 1\n[mcp_servers.dlnet] # managed\nurl = "http://127.0.0.1:8781/mcp"\n[mcp_servers.dlnet.http_headers]\nAuthorization = "x"\n'
    rest, ours = mcp_clients._toml_without(toml)
    assert "mcp_servers.dlnet" not in rest and len(ours) == 4
    rest2, ours2 = mcp_clients._toml_without(
        '[mcp_servers.dlnet.http_headers]\nAuthorization = "x"\n'
    )
    assert "mcp_servers.dlnet" not in rest2 and len(ours2) == 2


# --------------------------- BUG-121..125: Zoo, Tensor LoRA & Paper Import fixes


def test_bug_121_to_125_lora_zoo_and_paper_import():
    """Was: TensorLoRA ignored dtype/device; TransformerConv overflowed fp16; rpow wrong; SDTA/SGFormer NaN; draft YAML."""
    import yaml

    from dlnet.paper_import import card, rebuild_check
    from dlnet.tensor_lora import apply_tensor_lora, merge_tensor_lora
    from dlnet.zoo import OPS
    from dlnet.zoo.ops_graph2 import full_attention_conv
    from dlnet.zoo.ops_pyg import TransformerConv

    # BUG-121: dtype preserved through apply + merge
    m = torch.nn.Sequential(torch.nn.Linear(8, 8).double())
    apply_tensor_lora(m, fmt="lora", rank=2)
    assert m[0].A.dtype == torch.float64 and m[0].B.dtype == torch.float64
    merge_tensor_lora(m)
    assert m[0].weight.dtype == torch.float64

    # BUG-122: TransformerConv under fp16 with isolated node produces finite output
    tc = TransformerConv(n=3, i=4, o=4, heads=2, concat=True, beta=False).half()
    h = torch.randn(1, 3, 4, dtype=torch.float16)
    a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float16)
    out = tc.nodes(h, a)
    assert torch.isfinite(out).all()

    # BUG-123: scalar ** param (rpow) rebuilds accurately
    class PowMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
            self.fc = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.fc(x * (2.0**self.p))

    res = rebuild_check(PowMod().eval(), "vec", [4], classes=2)
    assert res["level"] == "B" and res["max_abs_diff"] < 1e-5

    # BUG-124: SDTABlock rejects c=4, scales=3 at build time; SGFormer finite on zero q
    with pytest.raises(ValueError, match="sdta_block"):
        OPS["sdta_block"].build(
            (4, 8, 8), "map", scales=3, heads=4, expand=2.0, pos_emb=False, ls=1e-6
        )
    sg = full_attention_conv(
        torch.zeros(1, 4, 2, 8), torch.randn(1, 4, 2, 8), torch.randn(1, 4, 2, 8)
    )
    assert torch.isfinite(sg).all()

    # BUG-125: _flow quotes YAML strings with ': '
    assert yaml.safe_load(f"name: {card._flow('MyNet: v1')}") == {"name": "MyNet: v1"}


# ------------------------------------ BUG-155..176: Training Lab, experiments, remote training
# a stand-in for the train.py of a package: same flags, same files, no torch (0.1 s an epoch when long)
LAB_TRAIN = """
import argparse, json, os, time
from pathlib import Path
p = argparse.ArgumentParser()
for f in ("--data", "--target", "--epochs", "--seed", "--device", "--amp", "--lr", "--wd", "--batch"):
    p.add_argument(f)
a = p.parse_args()
out = open(Path(os.environ["DLNET_TRACK"]) / "metrics.jsonl", "a", buffering=1)
n = int(a.epochs or 1)
for e in range(1, n + 1):
    out.write(json.dumps({"epoch": e, "val": 0.5 + float(a.lr or 0), "train_loss": 1.0}) + "\\n")
    time.sleep(0.1 if n > 50 else 0)
out.write(json.dumps({"final": True, "val": {"score": 0.5}, "test": {"score": 0.5}}) + "\\n")
Path("model.pt").write_text(f"weights of lr {a.lr}")
Path("preprocess.json").write_text("{}")
"""


def _lab_package(root: Path, rel: str = "runs/r/top1_a", hidden: int = 8) -> str:
    """A sealed package; another `hidden` is another network under the same name."""
    from dlnet import manifest

    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.py").write_text(LAB_TRAIN)
    arch = {"family": "mlp", "lr": 0.01, "wd": 0.0, "batch": 8, "hidden": hidden}
    (d / "config.yaml").write_text(
        json.dumps({"plugin": "arrays", "arch": arch, "recipe": {"epochs": 1}})
    )
    manifest.seal(d)
    return rel


@pytest.fixture
def lab_home(monkeypatch, tmp_path):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")


@pytest.fixture
def lab_ws(tmp_path):
    from dlnet import service, sweep, trials

    ws = service.Workspace(tmp_path / "w")
    (ws.root / "data" / "d.csv").write_text("a,y\n1,2\n2,3\n")
    jobs = service.Jobs(ws, 2)
    t = trials.Trials(ws, jobs)
    yield ws, t, sweep.Sweeps(t)
    jobs.shutdown()


def _lab_until(read, sec: float = 20.0) -> dict:
    """The record once it has ended, or as it is after `sec` seconds."""
    end = time.monotonic() + sec
    while (got := read())["status"] in ("queued", "running", "pending") and time.monotonic() < end:
        time.sleep(0.1)
    return got


def _lab_trained(t, pkg: str, hp: dict | None = None) -> dict:
    tid = t.start(pkg, "data/d.csv", hp or {"epochs": 1})["id"]
    return _lab_until(lambda: t.get(tid))


def test_bug_155_a_refused_close_does_not_freeze_the_archive(lab_home, tmp_path):
    """Was: `exp close` refused because main was dirty, after it had copied the runs to
    runs/archive; the later `exp merge` kept those old files, so the archive of the merged
    experiment (the baseline of the next one) held the numbers from before the fix."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp import verdict
    from dlnet.exp.errors import ExpError

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root, values=G.WORSE)
    G.git(root, "checkout", "-q", "main")
    (root / "a.txt").write_text("an edit")
    with pytest.raises(ExpError, match="uncommitted changes"):
        exp.close(root, exp_id, "no gain")
    assert not verdict.archive_dir(root, exp_id).exists()
    G.git(root, "checkout", "-q", "--", "a.txt")
    (wt / "fix.txt").write_text("fix")
    G.commit_all(wt, "fix")
    G.write_runs(wt, exp_id, G.BETTER)
    assert exp.merge(root, exp_id)["merged"]
    assert verdict._values(verdict.runs_of(root, exp_id), "val_acc") == G.BETTER


def test_bug_155_other_runs_in_the_archive_are_moved_aside(lab_home, tmp_path, capsys):
    """An archive that a 2.19.1 close left does not stay the archive, and is not deleted either."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp import verdict

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    kept = verdict.archive_dir(root, exp_id)
    G.write_runs(wt, exp_id, G.WORSE, base_dir=kept)
    half = kept.with_name(f".{exp_id}.new")  # a copy that was killed
    (half / "seed-9").mkdir(parents=True)
    got = exp.merge(root, exp_id)
    assert verdict._values(verdict.runs_of(root, exp_id), "val_acc") == G.BETTER
    old = _lab_values(Path(got["runs_aside"]), root)
    assert old == G.WORSE and not half.exists()
    # trained again after the merge: the archive keeps the runs that were judged
    G.write_runs(wt, exp_id, G.TIE)
    assert cli.main(["exp", "close", exp_id, "--repo", str(root)]) == 0
    said = capsys.readouterr().out
    assert "other runs than the archived ones were kept in" in said
    assert verdict._values(verdict.runs_of(root, exp_id), "val_acc") == G.BETTER
    assert _lab_values(Path(said.split("kept in ")[1].splitlines()[0]), root) == G.TIE


def _lab_values(folder: Path, root: Path) -> dict:
    from dlnet.exp import lifecycle, verdict

    return verdict._values(lifecycle.read_runs(folder, root), "val_acc")


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("step", ["copy", "registry"])
def test_bug_155_a_close_that_fails_puts_the_archive_back(
    lab_home, tmp_path, monkeypatch, step, before
):
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp import landing, verdict

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    kept = verdict.archive_dir(root, exp_id)
    if before:
        G.write_runs(wt, exp_id, G.WORSE, base_dir=kept)

    def full(*a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        if step == "copy":
            m.setattr(landing.shutil, "copy2", full)
        else:
            m.setattr(landing.registry, "update", full)
        with pytest.raises(OSError, match="disk full"):
            exp.close(root, exp_id, "no gain")
    assert wt.is_dir() and kept.exists() is before
    if before:
        assert _lab_values(kept, root) == G.WORSE
        assert [p.name for p in kept.parent.iterdir() if not p.name.startswith(".")] == [exp_id]
    out = exp.close(root, exp_id, "no gain")  # and the same call again goes through
    assert _lab_values(kept, root) == G.BETTER and bool(out["runs_aside"]) is before


def test_bug_156_a_merged_row_counts_as_best_on_main_without_its_runs(lab_home, tmp_path):
    """Was: `val_acc=0.9503 vs E001 0.9000 (...)`, the cell `exp merge` writes, was not read as a
    number, so in a fresh clone (runs are not in git) the gate took the weaker E001 as the best."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp import lifecycle, verdict

    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    assert exp.merge(root, exp_id)["merged"]
    new = tmp_path / "clone"
    G.git(tmp_path, "clone", "-q", "-b", "main", str(root), str(new))
    rows = lifecycle.log_rows(new)
    best = verdict.choose_baseline(new, rows, "E009", "x", "val_acc", "max")
    assert best["best_id"] == exp_id


@pytest.mark.parametrize(("cell", "value"), [
    ("val_acc=0.91", 0.91), ("test_acc=0.5; val_acc=9.1e-1 (n=3)", 0.91), ("val_acc=-2 vs E001 1", -2.0),
    ("val_acc=91%", None), ("val_acc=nan", None), ("val_acc=", None), ("test_acc=0.5", None),
])  # fmt: skip
def test_bug_156_the_number_of_a_result_cell(tmp_path, cell, value):
    from dlnet.exp import verdict

    assert verdict.score(tmp_path, {"ID": "E009", "result": cell}, "val_acc") == value


def test_bug_156_a_finished_row_without_a_number_is_named(lab_home, tmp_path):
    """Was: a finished experiment of main without a value was left out of the comparison in silence."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.project import explog

    root = G.make_project(tmp_path)
    G.git(root, "checkout", "-q", "main")
    explog.append_row(root / "experiments" / "LOG.md", {
        "ID": "E002", "hypothesis": "h", "config": "-", "commit": "-", "data": "-",
        "result": "see the paper", "mlflow": "-", "status": "done"})  # fmt: skip
    G.commit_all(root, "log E002")
    G.git(root, "checkout", "-q", "dev")
    exp_id, _ = G.make_exp(root)
    report = exp.validate(root, exp_id)
    assert report["baseline"]["unscored"] == ["E002"]
    assert any("Not compared" in n and "E002" in n for n in report["notes"])


def test_bug_157_the_default_output_of_design_can_be_trained(lab_ws, monkeypatch):
    """Was: `dlnet design` writes to dlnet_out/ by default and `dlnet trials train --package
    dlnet_out/top1_a` refused it since 2.19.1 (it trained in 2.19.0)."""
    ws, _, _ = lab_ws
    pkg = _lab_package(ws.root, "dlnet_out/top1_a")
    monkeypatch.chdir(ws.root)
    argv = ["trials", "train", "--package", pkg, "--data", "data/d.csv", "--epochs", "1"]
    assert cli.main(argv) == 0
    argv = ["sweep", "run", "--package", pkg, "--data", "data/d.csv", "--space", "lr=0.1"]
    assert cli.main(argv) == 0
    (ws.root / pkg / "train.py").write_text("print('edited')")  # the manifest still decides
    argv = ["trials", "train", "--package", pkg, "--data", "data/d.csv"]
    assert cli.main(argv) == 2


@pytest.mark.parametrize("child", [False, True])
def test_bug_157_a_job_may_not_train_outside_runs(lab_ws, child):
    """The page Commands and the MCP server run `dlnet trials train` as a job: BUG-098 stays closed
    for it, and for whatever the job starts."""
    from dlnet import service

    ws, t, _ = lab_ws
    pkg = _lab_package(ws.root, "data/p")
    argv = [*service.python(), "trials", "train", "--package", pkg, "--data", "data/d.csv",
            "--workspace", str(ws.root)]  # fmt: skip
    if child:
        code = "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)"
        argv = [sys.executable, "-c", code, *argv]
    env = {"PYTHONPATH": str(Path(__file__).parents[1])}
    job = t.jobs.submit("cli", argv, env=env)
    assert job.done.wait(90)
    assert job.returncode == 2 and "write-protected folder" in "".join(t.jobs.log_tail(job))
    assert not (ws.root / "trials").exists() or not list((ws.root / "trials").glob("tr-*"))


def test_bug_157_a_dashboard_leaves_the_sweep_of_a_terminal_to_it(lab_ws):
    """The dashboard moves every running sweep on: it must not mark the trials it may not start as
    failed while the command line that may start them is at work."""
    from dlnet import sweep, trials

    ws, t, s = lab_ws
    pkg = _lab_package(ws.root, "dlnet_out/top1_a")
    mine = sweep.Sweeps(trials.Trials(ws, t.jobs, any_folder=True))
    sid = mine.start([pkg], "data/d.csv", "lr=0.1,0.2", driver=False)["id"]
    _lab_until(lambda: t.get(mine.get(sid, advance=False)["items"][0]["trial"]))
    seen = s.get(sid)
    assert seen["status"] == "running" and "write-protected" in seen["waiting"]
    assert _lab_until(lambda: mine.get(sid))["status"] == "done"
    other = s.start([pkg], "data/d.csv", "lr=0.1", driver=False)  # its own sweep: refused at once
    assert other["status"] == "failed" and "write-protected" in other["error"]


def test_bug_158_a_deleted_trial_does_not_keep_its_slot(lab_ws):
    """Was: a deleted trial counted as running, so a sweep with one local slot waited for ever."""
    ws, t, s = lab_ws
    g = s.start([_lab_package(ws.root)], "data/d.csv", "lr=0.001,0.002", driver=False)
    first = g["items"][0]["trial"]
    _lab_until(lambda: t.get(first))
    t.delete(first)
    assert _lab_until(lambda: s.get(g["id"]), 8)["status"] == "done"


@pytest.mark.parametrize("action", ["cancel", "promote"])
def test_bug_159_cancel_and_promote_survive_a_deleted_trial(lab_ws, action):
    """Was: `sweep cancel` stopped at the first deleted trial and left the others training;
    `sweep promote` refused a finished sweep that `show` ranks."""
    import contextlib

    from dlnet import service, sweep

    ws, t, s = lab_ws
    long = action == "cancel"
    g = s.start([_lab_package(ws.root)], "data/d.csv", "lr=0.001,0.002",
                hparams={"epochs": 300 if long else 1}, local_slots=2, driver=False)  # fmt: skip
    first, second = (i["trial"] for i in g["items"])
    if long:
        t.cancel(first)
    else:
        _lab_until(lambda: s.get(g["id"]))
    t.delete(first)
    with contextlib.suppress(service.ServiceError):
        getattr(s, action)(g["id"])
    if long:
        assert _lab_until(lambda: t.get(second), 3)["status"] == "cancelled"
    else:
        assert (ws.root / "runs/r/top1_a" / sweep.BEST_FILE).exists()


def test_bug_159_cancel_stops_the_others_and_then_says_what_it_could_not(lab_ws, monkeypatch):
    from dlnet import service

    ws, t, s = lab_ws
    g = s.start([_lab_package(ws.root)], "data/d.csv", "lr=0.001,0.002", hparams={"epochs": 300},
                local_slots=2, driver=False)  # fmt: skip
    first, second = (i["trial"] for i in g["items"])
    real = t.cancel

    def cancel(tid):
        if tid == first:
            raise service.ServiceError(
                f"trial {tid} runs in another process", error_id="E-JOB-BUSY"
            )
        return real(tid)

    monkeypatch.setattr(t, "cancel", cancel)
    with pytest.raises(service.ServiceError, match=first) as e:
        s.cancel(g["id"])
    assert e.value.error_id == "E-JOB-BUSY"
    assert _lab_until(lambda: t.get(second), 3)["status"] == "cancelled"
    real(first)


def test_bug_160_a_colab_trial_is_not_a_success_with_half_its_curve(tmp_path, monkeypatch):
    """Was: the last download of metrics.jsonl was tried once and its failure ignored: the trial
    succeeded with the best validation of the last poll, and a sweep ranked it by that number."""
    import subprocess

    from dlnet import colab, colab_runner, trials

    d = tmp_path / "trials" / "tr-1"
    (d / "package").mkdir(parents=True)
    (tmp_path / "d.csv").write_text("a\n1\n")
    t = {"id": "tr-1", "data": "d.csv", "hparams": {}, "colab": {"session": "s", "gpu": "T4"}}
    (d / "trial.json").write_text(json.dumps(t))
    (d / "metrics.jsonl").write_text('{"epoch": 1, "val": 0.4}\n')  # what the 20 s poll had
    whole = '{"epoch": 1, "val": 0.4}\n{"epoch": 2, "val": 0.9}\n{"final": true, "val": {}}\n'
    asked: list[str] = []

    def run(args, timeout=60, stdin=""):
        if args[0] == "download":
            asked.append(args[3])
            if args[3].endswith("metrics.jsonl") and sum("metrics" in a for a in asked) == 1:
                return 1, "connection reset"  # once
            Path(args[4]).write_text(whole if args[3].endswith("metrics.jsonl") else "w")
        return 0, "ok"

    said = f"print('{colab_runner.SAVED} model.pt preprocess.json')"
    monkeypatch.setattr(colab, "run", run)
    monkeypatch.setattr(colab_runner, "RETRY_SECONDS", 0)
    monkeypatch.setattr(
        colab,
        "popen",
        lambda a, **k: subprocess.Popen([sys.executable, "-c", said], text=True, **k),
    )
    code = colab_runner.main(str(d))
    assert code != 0 or trials.summarize(d)["best_val"] == 0.9


@pytest.mark.parametrize(("polled", "code"), [(True, 5), (False, 0)])
def test_bug_160_metrics_that_never_arrive(tmp_path, monkeypatch, capsys, polled, code):
    """Lost epochs are a failure; a train.py that writes no metrics at all is none."""

    def answer(args):
        if polled and args[0] == "exec" or polled and args[0] == "upload":
            (tmp_path / "trials" / "tr-1" / "metrics.jsonl").write_text(
                '{"epoch": 1, "val": 0.4}\n'
            )
        return (1, "no such file") if "metrics.jsonl" in args[-2] else (0, "x")

    got, calls, _ = _colab_trial(tmp_path, monkeypatch, answer)
    assert got == code and calls[-1] == "stop"
    assert ("could not fetch the last epochs" in capsys.readouterr().out) is polled


def test_bug_161_close_does_not_lose_commits_of_a_detached_head(lab_home, tmp_path):
    """Was: `exp close` removed a worktree on a detached HEAD without a word: the commits made there
    were on no branch any more, also not on the archive branch."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp.errors import ExpError

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    G.git(wt, "checkout", "-q", "--detach")
    (wt / "work.py").write_text("x = 1\n")
    sha = G.commit_all(wt, "work")
    with pytest.raises(ExpError, match="detached HEAD"):
        exp.close(root, exp_id, "no gain")
    assert wt.is_dir()
    G.git(wt, "branch", "kept")  # what the message says
    assert exp.close(root, exp_id, "no gain")["worktree_removed"]
    assert G.git(root, "rev-parse", "kept") == sha


def test_bug_161_a_detached_head_without_commits_of_its_own_closes(lab_home, tmp_path):
    import exp_gate_fixtures as G

    from dlnet import exp

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    G.git(wt, "checkout", "-q", "--detach", "HEAD~1")
    assert exp.close(root, exp_id, "no gain")["worktree_removed"] and not wt.exists()


def test_bug_162_weights_of_an_old_design_do_not_enter_the_new_package(lab_ws):
    """Was: `trials promote` copied the weights of the network that was designed before into the
    package a second design had written under the same name."""
    from dlnet import service

    ws, t, _ = lab_ws
    pkg = _lab_package(ws.root, hidden=8)
    old = _lab_trained(t, pkg)
    _lab_package(ws.root, hidden=64)
    with pytest.raises(service.ServiceError, match="designed again"):
        t.promote(old["id"])
    assert not (ws.root / pkg / "model.pt").exists()
    assert t.promote(_lab_trained(t, pkg)["id"])["promoted"]  # one of this package goes in
    file = t.path(old["id"]) / "trial.json"  # a trial of 2.19.1 does not say what it was made of
    rec = {k: v for k, v in json.loads(file.read_text()).items() if k != "made_of"}
    file.write_text(json.dumps(rec))
    assert t.promote(old["id"])["promoted"]


def test_bug_162_a_sweep_leaves_a_package_that_was_designed_again_alone(lab_ws):
    """The sibling: `sweep promote` also wrote best_hparams.json of the old network."""
    from dlnet import service, sweep

    ws, _, s = lab_ws
    pkg = _lab_package(ws.root, hidden=8)
    sid = s.start([pkg], "data/d.csv", "lr=0.1", driver=False)["id"]
    _lab_until(lambda: s.get(sid))
    _lab_package(ws.root, hidden=64)
    with pytest.raises(service.ServiceError, match="designed again"):
        s.promote(sid)
    assert not (ws.root / pkg / sweep.BEST_FILE).exists()


def test_bug_163_two_resumes_at_once_start_one_training(lab_ws, monkeypatch):
    """Was: two resume requests at the same time (a double click) both started: two processes wrote
    one metrics.jsonl and one last.pt, and only the second could be stopped."""
    import contextlib

    from dlnet import service, trials

    ws, t, _ = lab_ws
    tid = t.start(_lab_package(ws.root), "data/d.csv", {"epochs": 100})["id"]
    time.sleep(0.5)
    t.cancel(tid)
    (t.path(tid) / "last.pt").write_text("checkpoint")
    gate, launch = threading.Barrier(2), t._launch

    def slow(*args, **kw):  # the time between the check and the start, made long enough to repeat
        time.sleep(0.3)
        launch(*args, **kw)

    monkeypatch.setattr(t, "_launch", slow)

    def go():
        gate.wait()
        with contextlib.suppress(service.ServiceError):
            t.resume(tid)

    both = [threading.Thread(target=go) for _ in range(2)]
    for th in both:
        th.start()
    for th in both:
        th.join()
    assert sum(j.status not in trials.FINAL for j in t.jobs.jobs.values()) == 1


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_bug_164_a_signal_to_trials_train_stops_the_training(lab_ws, name):
    """Was: SIGTERM (or a closed terminal) ended `dlnet trials train` and `dlnet sweep run` and left
    the training running, as BUG-011 and BUG-015 did for the servers."""
    import signal
    import subprocess

    from dlnet import service

    ws, _, _ = lab_ws
    argv = [sys.executable, "-m", "dlnet", "trials", "train", "--package", _lab_package(ws.root),
            "--data", "data/d.csv", "--epochs", "600", "--workspace", str(ws.root)]  # fmt: skip
    p = subprocess.Popen(argv, cwd=Path(__file__).parents[1], stdout=subprocess.DEVNULL)
    pid, end = None, time.monotonic() + 40
    while pid is None and time.monotonic() < end:
        time.sleep(0.2)
        for f in (ws.root / "jobs").glob("job-*.json"):
            pid = json.loads(f.read_text()).get("pid")
    assert pid is not None
    p.send_signal(getattr(signal, name))
    p.wait(20)
    time.sleep(1)
    alive = service.pid_alive(pid)
    if alive:
        os.killpg(pid, signal.SIGKILL)
    assert not alive


def test_bug_164_nohup_and_other_threads_keep_their_signals(monkeypatch):
    import signal

    from dlnet import trials_cli

    seen = []

    def look():
        with trials_cli.stop_on_signals():
            seen.append(signal.getsignal(signal.SIGHUP))

    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # what `nohup` does
    try:
        look()
        assert seen == [signal.SIG_IGN] and signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        th = threading.Thread(target=look)
        th.start()
        th.join()
        assert seen[1] is signal.SIG_DFL
        look()
        assert callable(seen[2]) and signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)


def test_bug_166_a_clone_has_the_hyperparameters_of_its_trial(lab_ws):
    """Was: a clone took the learning rate a sweep had promoted into the package since."""
    ws, t, s = lab_ws
    pkg = _lab_package(ws.root)
    first = _lab_trained(t, pkg, {"epochs": 2})
    sid = s.start([pkg], "data/d.csv", "lr=0.3", driver=False)["id"]
    _lab_until(lambda: s.get(sid))
    s.promote(sid)
    clone = t.clone(first["id"])
    lr = clone["hparams"].get("lr")
    assert lr in (None, first["searched"]["lr"])


def test_bug_167_a_trial_of_a_dead_server_is_lost_when_its_pid_is_reused(lab_ws):
    """Was: a trial left `running` by a crash stayed so for ever when an unrelated process had the
    process id of the old server; cancel, resume and delete all refused."""
    import subprocess

    from dlnet import service, trials

    ws, t, _ = lab_ws
    tid = _lab_trained(t, _lab_package(ws.root))["id"]
    record = t.path(tid) / "trial.json"
    rec = {**json.loads(record.read_text()), "status": "running", "finished": None}
    record.write_text(json.dumps(rec))
    file = ws.root / "jobs" / f"{rec['job_id']}.json"
    other = subprocess.Popen(["sleep", "60"])  # it started after the job below did
    try:
        job = {**json.loads(file.read_text()), "status": "running", "finished": None, "returncode": None,
               "owner": other.pid, "pid": None, "created": 1e9, "started": 1e9}  # fmt: skip
        file.write_text(json.dumps(job))
        again = trials.Trials(ws, service.Jobs(ws, 1))
        assert again.get(tid)["status"] == "lost"
    finally:
        other.kill()
        other.wait()


def test_bug_167_a_run_name_reserved_by_a_reused_pid_is_free(tmp_path):
    from dlnet import service

    ws = service.Workspace(tmp_path / "w")
    out = ws.run_dir("a", "design")
    lock = ws._run_lock(out)
    with pytest.raises(service.ServiceError):  # this process still has it
        ws.run_dir("a", "design")
    lock.write_text(f"{os.getpid()} the-boot-before:1")
    assert ws.run_dir("a", "design") == out
    lock.write_text(str(os.getpid()))  # a lock of 2.19.1 says only the id
    with pytest.raises(service.ServiceError):
        ws.run_dir("a", "design")
    lock.write_text("x")
    assert ws.run_dir("a", "design") == out
    assert service.process_start(2**22 + 5) is None and service.same_process(2**22 + 5, "b:1")


def test_bug_168_a_reused_pid_is_not_a_live_agent(lab_home, tmp_path):
    """Was: the claim of an agent that died without a release blocked merge as soon as any other
    process got its process id (after a reboot, for example)."""
    import subprocess

    import exp_gate_fixtures as G

    from dlnet import exp

    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    other = subprocess.Popen(["sleep", "60"])  # started after the claim: not the agent
    try:
        exp.claim_agent(root, exp_id, session="dead", pid=other.pid)
        registry_file = root / ".dlnet" / "registry" / "worktrees.json"
        doc = json.loads(registry_file.read_text())
        assert exp.running_in(root, exp_id)[0]["session"] == "dead"  # the process that claimed it
        doc["worktrees"][exp_id]["agents"][0]["start"] = "the-boot-before:1"
        registry_file.write_text(json.dumps(doc))
        assert exp.running_in(root, exp_id) == []
    finally:
        other.kill()
        other.wait()


def test_bug_169_the_token_of_one_mlflow_server_is_not_sent_to_another(tmp_path, monkeypatch):
    """Was: MLFLOW_TRACKING_URI in the environment replaced the address of `dlnet mlflow set` and kept
    its token: the token of the first server went to the second."""
    from fakes import FakeMlflow

    from dlnet import mlflow_cli

    server, seen = FakeMlflow(), []
    real = server.answer

    def answer(method, path, body, headers):
        seen.append(headers.get("Authorization"))
        return real(method, path, body, headers)

    server.answer = answer
    mlflow_cli.save(tmp_path, {"uri": "http://a.invalid:5000", "token": "OF-A", "enabled": True})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", server.url)
    try:
        mlflow_cli.status(tmp_path)
    finally:
        server.close()
    assert seen
    assert "Bearer OF-A" not in seen


@pytest.mark.parametrize(("given", "want"), [
    ({}, {"token"}),
    ({"URI": "http://a.invalid:5000/"}, {"token"}),  # the same server, said twice
    ({"URI": "http://b.invalid"}, set()),
    ({"USERNAME": "me", "PASSWORD": "p"}, {"username", "password"}),
    ({"TOKEN": "mine"}, {"token"}),
])  # fmt: skip
def test_bug_169_which_sign_in_goes_out(tmp_path, monkeypatch, given, want):
    from dlnet import mlflow_cli

    mlflow_cli.save(tmp_path, {"uri": "http://a.invalid:5000", "token": "OF-A", "enabled": True})
    for k, v in given.items():
        monkeypatch.setenv(f"MLFLOW_TRACKING_{k}", v)
    got = mlflow_cli.effective(tmp_path)
    assert {k for k in ("token", "username", "password") if mlflow_cli.VARS[k] in got} == want
    if "TOKEN" in given:
        assert got["MLFLOW_TRACKING_TOKEN"] == "mine"
        mlflow_cli.save(
            tmp_path, {"uri": "http://a", "username": "u", "password": "p", "enabled": True}
        )
        assert "MLFLOW_TRACKING_USERNAME" not in mlflow_cli.effective(tmp_path)


def test_bug_170_two_projects_of_one_name_are_not_guessed(lab_home, tmp_path):
    """Was: with two registered projects named `lab` the name silently meant the one opened last."""
    from dlnet import exp_service, service
    from dlnet.gitops import project

    for parent in ("a", "b"):
        (tmp_path / parent / "lab").mkdir(parents=True)
        project.open_project(tmp_path / parent / "lab")
    with pytest.raises(service.ServiceError, match=r"a.lab.*b.lab"):
        exp_service.resolve_project("lab")
    b = tmp_path / "b" / "lab"
    assert exp_service.resolve_project(str(b)) == b.resolve()
    (tmp_path / "c" / "other").mkdir(parents=True)
    project.open_project(tmp_path / "c" / "other")
    assert exp_service.resolve_project("other").name == "other"


def test_bug_171_a_run_with_null_metrics_does_not_take_the_table_down(lab_home, tmp_path):
    """Was: one run.json with `"metrics": null` ended `exp status`, `exp validate` and the whole
    experiments table with AttributeError."""
    import exp_gate_fixtures as G

    from dlnet import exp

    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    file = wt / "runs" / exp_id / "seed-3" / "run.json"
    info = json.loads(file.read_text())
    file.write_text(json.dumps({**info, "status": "failed", "metrics": None}))
    assert [r["id"] for r in exp.rows(root)] == [exp_id]


def test_bug_172_sweep_promote_says_when_the_weights_were_kept(lab_ws, capsys):
    """Was: `sweep promote` printed "weights of tr-... copied" when better weights stayed in place."""
    ws, t, s = lab_ws
    pkg = _lab_package(ws.root)
    t.promote(_lab_trained(t, pkg, {"lr": 0.4})["id"])
    sid = s.start([pkg], "data/d.csv", "lr=0.001", driver=False)["id"]
    _lab_until(lambda: s.get(sid))
    assert cli.main(["sweep", "promote", sid, "--workspace", str(ws.root)]) == 0
    assert (ws.root / pkg / "model.pt").read_text() == "weights of lr 0.4"  # kept
    assert not capsys.readouterr().out.strip().endswith("copied")


@pytest.mark.parametrize(("command", "idle"), [
    ("/usr/bin/python /home/u/mcp-lab/.dlnet/worktrees/E002/scripts/train.py E002", False),
    ("bash /home/u/mcp-lab/run.sh", False),
    ("/home/u/mcp-lab/.venv/bin/python -m lab.train", False),
    ("node /home/u/.npm/_npx/1/node_modules/some-mcp-server/dist/index.js", True),
    ("npx -y @mcp/server-files", True),
    ("/usr/bin/python3 /home/u/.local/bin/mcp-server-git", True),
])  # fmt: skip
def test_bug_173_a_training_in_a_folder_named_mcp_is_not_idle(command, idle):
    """Was: a path with the part `mcp-lab` made every training of that project count as an MCP
    server that only sits there, so update and merge went on while it trained."""
    from dlnet.exp import agents

    assert agents.is_idle(command) is idle


@pytest.mark.parametrize("bad", [{"epochs": 0}, {"epochs": -3}, {"batch": 0}, {"lr": float("nan")}])
def test_bug_174_a_trial_that_cannot_train_is_refused(lab_ws, bad):
    """Was: `trials train --epochs 0` started and failed with "training diverged: no finite
    validation score in 0 epoch(s)"; a sweep refuses the same values (BUG-094)."""
    from dlnet import service

    ws, t, _ = lab_ws
    with pytest.raises(service.ServiceError):
        t.start(_lab_package(ws.root), "data/d.csv", bad)
    hp = t.start(_lab_package(ws.root), "data/d.csv", {"wd": 0, "seed": 0, "epochs": "2"})[
        "hparams"
    ]
    assert (hp["wd"], hp["seed"], hp["epochs"]) == (0, 0, 2)


def test_bug_175_merge_with_a_tag_when_git_signs_tags(lab_home, tmp_path, monkeypatch):
    """Was: with `tag.gpgSign=true` in the git settings `exp merge --tag` ended with
    `fatal: no tag message?` (or an open editor, with main locked)."""
    import exp_gate_fixtures as G

    from dlnet import exp

    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    G.git(root, "config", "tag.gpgSign", "true")
    monkeypatch.setenv("GIT_EDITOR", "true")
    assert exp.merge(root, exp_id, exp.Options(tag=True))["merged"]


def test_bug_176_an_empty_trial_json_does_not_break_the_sweeps(lab_ws):
    """Was: one unreadable trial.json made `sweep list` and `trials show|delete` end in TypeError."""
    from dlnet import service, trials

    ws, t, s = lab_ws
    sid = s.start([_lab_package(ws.root)], "data/d.csv", "lr=0.1", driver=False)["id"]
    tid = _lab_until(lambda: s.get(sid))["items"][0]["trial"]
    (t.path(tid) / "trial.json").write_text("")
    assert [r["id"] for r in s.listing(advance=False)] == [sid]
    for act in (t.get, t.cancel, t.resume, t.promote, t.clone):
        with pytest.raises(service.ServiceError, match="cannot be read"):
            act(tid)
    job = next(j for j in t.jobs.jobs.values() if j.extra["trial"] == tid)
    job.status = "running"  # its record is gone, its process is not
    with pytest.raises(service.ServiceError, match="stop it first"):
        t.delete(tid)
    job.status = "succeeded"
    (t.path(tid) / "trial.json").write_text("[1]")
    trials.Trials(ws).delete(tid)  # without a job queue too
    assert not (ws.root / "trials" / tid).exists()


def test_bug_176_an_empty_sweep_json_is_an_error_that_says_so(lab_ws):
    from dlnet import service, sweep

    ws, _, s = lab_ws
    sid = s.start([_lab_package(ws.root)], "data/d.csv", "lr=0.1", driver=False)["id"]
    _lab_until(lambda: s.get(sid))
    held = threading.Event(), threading.Event()

    def other_server():
        with sweep.Sweeps(s.trials).lock:
            held[0].set()
            held[1].wait(10)

    th = threading.Thread(target=other_server)
    th.start()
    held[0].wait(10)
    s.lock.wait = 0.1
    try:
        assert s.advance(sid)["id"] == sid  # another server moves the sweeps on: what it wrote last
    finally:
        held[1].set()
        th.join()
    (s.path(sid) / "sweep.json").write_text("")
    for act in (s.get, s.advance, s.cancel, s.promote, s.delete):
        with pytest.raises(service.ServiceError, match="cannot be read"):
            act(sid)
    assert s.listing() == []


# --------------------------- BUG-218..241: Projects, gitops, notebooks & examples


def _bug218_git(repo: Path, *args: str) -> str:
    import subprocess

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    res = subprocess.run(
        ["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=True
    )
    return res.stdout


def _bug218_init_repo(path: Path, *, with_commit: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _bug218_git(path, "init", "-b", "main")
    _bug218_git(path, "config", "user.name", "Test User")
    _bug218_git(path, "config", "user.email", "test@example.com")
    if with_commit:
        (path / ".gitignore").write_text(
            ".dlnet/worktree/\ndata/\nruns/\n__pycache__/\n.env\n", encoding="utf-8"
        )
        (path / "README.md").write_text("hello\n", encoding="utf-8")
        _bug218_git(path, "add", "-A")
        _bug218_git(path, "commit", "-m", "initial")
    return path


def test_bug_218_protect_main_guards_stash_and_worktree_writes(tmp_path, monkeypatch):
    """Was: an agent session on protected main could run stash_save, stash_drop,
    switch_branch(stash=True), or destructive worktree ops because they did not call
    guard.check_agent_write."""
    from dlnet.gitops import branch, worktrees
    from dlnet.gitops.repo import GitError

    r = _bug218_init_repo(tmp_path / "repo")
    # Human flow on main works (nearest legitimate use)
    (r / "README.md").write_text("human edit\n", encoding="utf-8")
    monkeypatch.delenv("DLNET_AGENT_SESSION", raising=False)
    assert branch.stash_save(r, "human stash")["saved"] is True
    assert branch.stash_apply(r, pop=True)["popped"] is True
    wt = worktrees.add_worktree(r, "exp1")

    # Agent session on main is refused for stash_save, stash_drop, switch_branch(stash=True),
    # worktree remove, and editing .gitignore on main via add_worktree
    monkeypatch.setenv("DLNET_AGENT_SESSION", "1")
    with pytest.raises(GitError, match="protect_main"):
        branch.stash_save(r, "agent wipe")
    assert (r / "README.md").read_text(encoding="utf-8") == "human edit\n"

    with pytest.raises(GitError, match="protect_main"):
        branch.stash_drop(r)
    with pytest.raises(GitError, match="protect_main"):
        branch.switch_branch(r, "exp1", stash=True)
    worktrees.add_worktree(r, "exp2")  # writes nothing on main: allowed, and so is its removal
    assert worktrees.remove_worktree(r, "exp2")["removed"].endswith("exp2")
    (r / ".gitignore").write_text("data/\n", encoding="utf-8")
    with pytest.raises(GitError, match="protect_main"):
        worktrees.add_worktree(r, "exp3")
    assert (r / ".gitignore").read_text(encoding="utf-8") == "data/\n"

    # Agent inside a non-main experiment worktree can still stash_save and stash_drop
    wt_path = Path(wt["path"])
    (wt_path / "README.md").write_text("agent edit on branch\n", encoding="utf-8")
    assert branch.stash_save(wt_path, "agent branch stash")["saved"] is True
    assert branch.stash_drop(wt_path)["dropped"] is True

    # the stash list is shared: from there it must not lose what was stashed on main
    monkeypatch.delenv("DLNET_AGENT_SESSION")
    branch.stash_save(r, "human work")
    monkeypatch.setenv("DLNET_AGENT_SESSION", "1")
    with pytest.raises(GitError, match="stashed on 'main'"):
        branch.stash_drop(wt_path)
    with pytest.raises(GitError, match="stashed on 'main'"):
        branch.stash_apply(wt_path, pop=True)
    assert len(branch.stash_list(r)) == 1
    assert branch.stash_apply(wt_path)["popped"] is False  # a copy takes nothing away

    # a worktree that is itself on the protected branch is not removed by an agent
    _bug218_git(r, "checkout", "-q", "-b", "dev")
    _bug218_git(r, "worktree", "add", str(tmp_path / "release"), "main")
    with pytest.raises(GitError, match="protect_main"):
        worktrees.remove_worktree(r, str(tmp_path / "release"), force=True)
    # with the rule switched off by a person, the agent may drop the stash
    (r / "dlnet.project.yaml").write_text("protect_main: false\n", encoding="utf-8")
    assert branch.stash_drop(wt_path)["dropped"] is True


def test_bug_218_the_agent_experiment_cycle_still_runs(tmp_path, monkeypatch):
    """Was: (nearest legitimate use) start, stash, commit and check of an agent in its worktree."""
    from dlnet import exp
    from dlnet.exp import work
    from dlnet.gitops import branch
    from dlnet.project import template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("cycle", tmp_path, git=True)["path"])
    _bug218_git(pdir, "checkout", "-q", "main")
    monkeypatch.setenv("DLNET_AGENT_SESSION", "1")
    wt = Path(exp.start(pdir, "a smaller network is enough")["abs_path"])
    (wt / "notes.txt").write_text("idea\n", encoding="utf-8")
    assert branch.stash_save(wt, "later")["saved"] is True
    assert not (wt / "notes.txt").exists()
    assert branch.stash_apply(wt, pop=True)["popped"] is True
    assert work.commit(pdir, "E001", "notes")["files"] == ["notes.txt"]


def test_bug_219_ref_args_reject_leading_dash_and_use_end_of_options(tmp_path):
    """Was: repo.diff(rev='--output=...') and sibling ref-taking git commands passed user refs
    without leading-dash checks or --end-of-options, allowing git flag injection."""
    from dlnet.gitops import branch, commit, github, repo, versions, worktrees

    r = _bug218_init_repo(tmp_path / "repo")
    marker = tmp_path / "injected.txt"
    with pytest.raises(repo.GitError):
        repo.diff(r, rev=f"--output={marker}")
    assert not marker.exists()

    with pytest.raises(repo.GitError):
        versions.create_version(r, "-d", "bad tag")
    with pytest.raises(repo.GitError):
        versions.restore_version(r, "-f")
    with pytest.raises(repo.GitError):
        versions.release_version(r, "-f")
    with pytest.raises(repo.GitError):
        branch.create_branch(r, "-b")
    with pytest.raises(repo.GitError):
        branch.create_branch(r, "ok", start_point="-n")
    with pytest.raises(repo.GitError):
        branch.switch_branch(r, "-f")
    with pytest.raises(repo.GitError):
        branch.delete_branch(r, "-D")
    with pytest.raises(repo.GitError):
        branch.compare_branches(r, "-f", "HEAD")
    with pytest.raises(repo.GitError):
        branch.compare_branches(r, "main", "-f")
    with pytest.raises(repo.GitError):
        branch.stash_apply(r, "-f")
    with pytest.raises(repo.GitError):
        branch.stash_drop(r, "-f")
    with pytest.raises(repo.GitError):
        worktrees.add_worktree(r, "w1", branch="-b")
    with pytest.raises(repo.GitError):
        worktrees.add_worktree(r, "w1", base="-b")
    with pytest.raises(repo.GitError):
        commit.pull(r, remote="-u")
    with pytest.raises(repo.GitError):
        commit.push(r, remote="-u")
    with pytest.raises(repo.GitError):
        commit.pull(r, branch="-u")
    with pytest.raises(github.GhError, match="valid tag"):
        github.create_release(r, "--draft")

    # Legitimate refs still work
    assert "+hello" in repo.diff(r, rev="HEAD")
    assert versions.create_version(r, "v1.0", "ok")["tag"] == "v1.0"


def test_bug_220_literal_pathspecs_for_special_filenames(tmp_path, monkeypatch):
    """Was: commit.commit, projects_service.revert/file_diff, repo.diff, and resolve passed raw
    filenames as git pathspecs, expanding glob metacharacters and failing on leading colons."""
    import subprocess

    from dlnet import projects_service
    from dlnet.gitops import commit, project, repo, resolve

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    r = _bug218_init_repo(tmp_path / "repo")
    specials = [
        "a[1].txt",
        "star*name.txt",
        "q?mark.txt",
        ":colon.txt",
        'space "quote".txt',
        "line1\nline2.txt",
    ]
    (r / "a1.txt").write_text("unselected\n", encoding="utf-8")
    for fn in specials:
        (r / fn).write_text("v1\n", encoding="utf-8")

    # Committing only a[1].txt must NOT stage or commit a1.txt
    res = commit.commit(r, "only bracket", files=["a[1].txt"])
    assert res["files"] == ["a[1].txt"]
    assert any(f["path"] == "a1.txt" for f in repo.changed_files(r))

    # All remaining special filenames commit cleanly
    res2 = commit.commit(r, "specials", files=specials[1:])
    assert set(res2["files"]) == set(specials[1:])
    commit.commit(r, "add a1", files=["a1.txt"])

    # Reverting a[1].txt via projects_service must NOT destroy edits in a1.txt
    (r / "a1.txt").write_text("important unsaved edits\n", encoding="utf-8")
    (r / "a[1].txt").write_text("discard me\n", encoding="utf-8")
    (r / ":colon.txt").write_text("colon v2\n", encoding="utf-8")
    project.open_project(r)
    assert "+colon v2" in repo.diff(r, path=":colon.txt")
    assert len(projects_service.file_diff(r, ":colon.txt")["hunks"]) == 1
    projects_service.revert({"path": str(r), "file": "a[1].txt", "confirm": True})
    assert (r / "a1.txt").read_text(encoding="utf-8") == "important unsaved edits\n"
    assert (r / "a[1].txt").read_text(encoding="utf-8") == "v1\n"

    # Conflict resolution on a[1].txt must NOT stage a1.txt
    _bug218_git(r, "checkout", "--", "a1.txt", ":(literal):colon.txt")
    _bug218_git(r, "checkout", "-b", "other")
    (r / "a[1].txt").write_text("other\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "other")
    _bug218_git(r, "checkout", "main")
    (r / "a[1].txt").write_text("mine\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "mine")
    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    (r / "a1.txt").write_text("dirty unrelated\n", encoding="utf-8")
    resolve.resolve_file(r, "a[1].txt", "theirs")
    staged = _bug218_git(r, "diff", "--cached", "--name-only").splitlines()
    assert staged == ["a[1].txt"]


def test_bug_221_over_seeds_separates_dirty_clean_and_reads_legacy_run_json(tmp_path, monkeypatch):
    """Was: runinfo._over_seeds averaged --allow-dirty scratch runs with clean runs at the same
    commit and hid +dirty in LOG.md."""
    from dlnet.project import experiments, explog, runinfo, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("mix_study", tmp_path, git=True)["path"])
    experiments.new_experiment(pdir, "check clean vs dirty")
    _bug218_git(pdir, "add", "-A")
    _bug218_git(pdir, "commit", "-m", "plan E001")
    head = _bug218_git(pdir, "rev-parse", "HEAD").strip()

    runinfo.finish_run(
        pdir,
        "E001",
        cfg={"seed": 1},
        state={"git": True, "commit": head, "dirty": True},
        metrics={"val_acc": 0.10},
        folder=runinfo.run_dir(pdir, "E001", 1),
    )
    runinfo.finish_run(
        pdir,
        "E001",
        cfg={"seed": 2},
        state={"git": True, "commit": head, "dirty": False},
        metrics={"val_acc": 0.90},
        folder=runinfo.run_dir(pdir, "E001", 2),
    )
    row = explog.read_rows(pdir / runinfo.LOG)[0]
    assert row["result"] == "val_acc=0.9000" and not row["commit"].endswith("+dirty")

    # a test number of the dirty run: the row then says where it is from, and back again
    runinfo.add_metrics(pdir, "E001", {"test_acc": 0.2}, folder=runinfo.run_dir(pdir, "E001", 1))
    row = explog.read_rows(pdir / runinfo.LOG)[0]
    assert row["commit"].endswith("+dirty") and "test_acc=0.2" in row["result"]
    runinfo.add_metrics(pdir, "E001", {"test_acc": 0.8}, folder=runinfo.run_dir(pdir, "E001", 2))
    row = explog.read_rows(pdir / runinfo.LOG)[0]
    assert row["commit"] == head[:12] and row["result"] == "val_acc=0.9000; test_acc=0.8000"

    # Legacy run.json missing `dirty` and `config_sha256` must still average cleanly
    legacy = runinfo.run_dir(pdir, "E001", 3)
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "run.json").write_text(
        json.dumps({"id": "E001", "commit": head, "status": "done", "metrics": {"val_acc": 0.70}}),
        encoding="utf-8",
    )
    runinfo.finish_run(
        pdir,
        "E001",
        cfg={"seed": 2},
        state={"git": True, "commit": head, "dirty": False},
        metrics={"val_acc": 0.90},
        folder=runinfo.run_dir(pdir, "E001", 2),
    )
    row2 = explog.read_rows(pdir / runinfo.LOG)[0]
    assert row2["result"] == "val_acc=0.8000; seeds=2"
    # eval of the old run itself: its missing key is not an error
    runinfo.add_metrics(pdir, "E001", {"val_acc": 0.70}, folder=legacy)
    assert explog.read_rows(pdir / runinfo.LOG)[0]["result"] == "val_acc=0.8000; seeds=2"


def test_bug_222_resolve_exact_conflict_markers_not_long_equals(tmp_path):
    """Was: resolve._scan_hunks used startswith('=======') so an 8-equals underline inside ours
    corrupted conflict resolution."""
    import subprocess

    from dlnet.gitops import resolve

    r = _bug218_init_repo(tmp_path / "repo")
    (r / "doc.rst").write_text("Title\n========\nbase\n", encoding="utf-8")
    _bug218_git(r, "add", "doc.rst")
    _bug218_git(r, "commit", "-m", "add doc")

    _bug218_git(r, "checkout", "-b", "other")
    (r / "doc.rst").write_text("Other Title\n========\nother\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "other")

    _bug218_git(r, "checkout", "main")
    (r / "doc.rst").write_text("Mine Title\n========\nmine\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "mine")

    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    resolve.resolve_file(r, "doc.rst", "theirs")
    assert (r / "doc.rst").read_text(encoding="utf-8") == "Other Title\n========\nother\n"


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_bug_222_a_heading_of_seven_letters_does_not_split_a_side(tmp_path, eol):
    """Was: a line `=======` of the file itself was taken for the marker between the two sides."""
    import subprocess

    from dlnet.gitops import resolve

    def text(*lines: str) -> bytes:
        return "".join(ln + eol for ln in lines).encode()

    r = _bug218_init_repo(tmp_path / "repo")
    _bug218_git(r, "config", "core.autocrlf", "false")
    doc = r / "doc.rst"
    mine, theirs = text("Install", "=======", "mine"), text("Updates", "=======", "other")
    doc.write_bytes(text("base"))
    _bug218_git(r, "add", "doc.rst")
    _bug218_git(r, "commit", "-m", "doc")
    _bug218_git(r, "checkout", "-b", "other")
    doc.write_bytes(theirs)
    _bug218_git(r, "commit", "-am", "other")
    _bug218_git(r, "checkout", "main")
    doc.write_bytes(mine)
    _bug218_git(r, "commit", "-am", "mine")
    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    assert "ambiguous" not in resolve.file_hunks(r, "doc.rst")[0]
    resolve.resolve_file(r, "doc.rst", "mine")
    assert doc.read_bytes() == mine
    _bug218_git(r, "checkout", "-m", "--", "doc.rst")  # the conflict again
    marked = doc.read_bytes()
    resolve.resolve_hunk(r, "doc.rst", 0, "both")
    assert doc.read_bytes() == mine + theirs

    # without the versions of git there is no way to know: said, not guessed
    _bug218_git(r, "checkout", "-m", "--", "doc.rst")
    raw = marked.decode()
    assert resolve.parse_hunks(raw)[0]["index"] == 0
    doc.write_bytes(raw.replace("mine", "edited").replace("other", "edited").encode())
    with pytest.raises(ValueError, match="by hand"):
        resolve.resolve_file(r, "doc.rst", "mine")
    assert b"<<<<<<<" in doc.read_bytes()
    assert resolve.parse_hunks("<<<<<<< a\nno middle\n>>>>>>> b\n") == []


def test_bug_224_push_named_branch_checks_target_branch_not_head(tmp_path):
    """Was: commit.push(repo, branch='feat') checked upstream and ahead_behind on HEAD instead
    of 'feat', refusing valid pushes and skipping first-push checks."""
    from dlnet.gitops import commit, repo

    bare = tmp_path / "bare.git"
    bare.mkdir()
    _bug218_git(bare, "init", "--bare", "-b", "main")

    r = _bug218_init_repo(tmp_path / "repo")
    _bug218_git(r, "remote", "add", "origin", str(bare))
    _bug218_git(r, "push", "-u", "origin", "main")

    _bug218_git(r, "checkout", "-b", "feat")
    (r / "f.txt").write_text("f1\n", encoding="utf-8")
    _bug218_git(r, "add", "f.txt")
    _bug218_git(r, "commit", "-m", "f1")
    _bug218_git(r, "push", "-u", "origin", "feat")

    (r / "f.txt").write_text("f2\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "f2")
    _bug218_git(r, "checkout", "main")

    res = commit.push(r, branch="feat", check_first_push=False)
    assert res["branch"] == "feat" and res["ahead_before"] == 1

    # Also a branch without its own upstream triggers first-push check even when main has upstream
    _bug218_git(r, "checkout", "-b", "unpushed")
    (r / "secret.txt").write_text("token = ghp_1234567890abcdefghij1234567890abcdef\n")
    _bug218_git(r, "add", "secret.txt")
    _bug218_git(r, "commit", "-m", "secret")
    _bug218_git(r, "checkout", "main")
    with pytest.raises(repo.GitError, match="project check"):
        commit.push(r, branch="unpushed")
    assert len(_bug218_git(r, "worktree", "list").splitlines()) == 1  # the check left nothing
    # the branch that is checked out does not matter: a clean one goes, whatever lies here
    _bug218_git(r, "branch", "clean", "main")
    (r / "junk.txt").write_text("token = ghp_1234567890abcdefghij1234567890abcdef\n")
    assert commit.push(r, branch="clean")["branch"] == "clean"
    assert repo.has_upstream(r, "clean") is True


def test_bug_225_restore_version_no_backup_preserves_dirty_work(tmp_path, monkeypatch):
    """Was: versions.restore_version(..., backup=False) wiped uncommitted edits via `git rm -rf .`
    before checking tree cleanliness or commit identity."""
    from dlnet.gitops import versions
    from dlnet.gitops.repo import GitError

    r = _bug218_init_repo(tmp_path / "repo")
    versions.create_version(r, "v1.0", "first")
    (r / "README.md").write_text("v2\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "v2")
    (r / "README.md").write_text("unsaved edits\n", encoding="utf-8")

    # work in the way: refused, with nothing touched
    head = _bug218_git(r, "rev-parse", "HEAD")
    with pytest.raises(GitError, match="uncommitted"):
        versions.restore_version(r, "v1.0", backup=False)
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"
    assert _bug218_git(r, "rev-parse", "HEAD") == head
    # a commit that cannot be made (here: signing fails) changes nothing either
    _bug218_git(r, "config", "commit.gpgsign", "true")
    _bug218_git(r, "config", "gpg.program", "false")
    with pytest.raises(GitError):
        versions.restore_version(r, "v1.0", backup=False)
    _bug218_git(r, "config", "--unset", "commit.gpgsign")
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"

    # Clean tree with missing user.name must also fail without mutating working tree
    _bug218_git(r, "checkout", "--", "README.md")
    _bug218_git(r, "config", "--unset", "user.name")
    _bug218_git(r, "config", "--unset", "user.email")
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    with pytest.raises(GitError):
        versions.restore_version(r, "v1.0", backup=False)
    assert (r / "README.md").read_text(encoding="utf-8") == "v2\n"

    # Clean tree with identity configured succeeds with backup=False (nearest legitimate use)
    _bug218_git(r, "config", "user.name", "Test User")
    _bug218_git(r, "config", "user.email", "test@example.com")
    (r / "new.txt").write_text("not in the way\n", encoding="utf-8")
    out = versions.restore_version(r, "v1.0", backup=False)
    assert out["backup"] is None and (r / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert (r / "new.txt").read_text(encoding="utf-8") == "not in the way\n"
    assert _bug218_git(r, "log", "-1", "--format=%H %s").split(" ", 1) == [
        out["commit_hash"], "Restore version v1.0\n"
    ]  # fmt: skip


def test_bug_225_restore_does_not_overwrite_an_ignored_file(tmp_path):
    """Was: a file that the version has and the project ignores by now was replaced silently."""
    from dlnet.gitops import versions
    from dlnet.gitops.repo import GitError

    r = _bug218_init_repo(tmp_path / "repo")
    (r / "table.csv").write_text("old\n", encoding="utf-8")
    _bug218_git(r, "add", "-A")
    _bug218_git(r, "commit", "-m", "table")
    versions.create_version(r, "v1")
    _bug218_git(r, "rm", "-q", "table.csv")
    with (r / ".gitignore").open("a", encoding="utf-8") as fh:
        fh.write("table.csv\n")
    _bug218_git(r, "commit", "-am", "ignore it")
    (r / "table.csv").write_text("hours of work\n", encoding="utf-8")
    with pytest.raises(GitError, match="in the way"):
        versions.restore_version(r, "v1")
    assert (r / "table.csv").read_text(encoding="utf-8") == "hours of work\n"


def test_bug_226_check_project_respects_lfs_and_skips_symlinks(tmp_path, monkeypatch):
    """Was: gitops.check.check_project flagged LFS-tracked files as too_large errors and followed
    symlinks to external files."""
    from dlnet.gitops import check

    for scope in ("GLOBAL", "SYSTEM"):  # Git LFS may be set up on this machine (it is on CI)
        monkeypatch.setenv(f"GIT_CONFIG_{scope}", os.devnull)
    r = _bug218_init_repo(tmp_path / "repo")
    (r / ".gitattributes").write_text(
        "*.pt filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8"
    )
    (r / "model.pt").write_bytes(b"x" * 2048)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("token = ghp_" + "A" * 40 + "\n", encoding="utf-8")
    (r / "link.txt").symlink_to(outside)

    rep = check.check_project(r, max_bytes=1024, warn_bytes=512)
    assert rep["ok"] is True
    assert not [e for e in rep["errors"] if e["kind"] in ("too_large", "secret")]
    assert not [w for w in rep["warnings"] if w["kind"] == "large_file"]

    # with Git LFS (here a filter that writes a short pointer, as it does) git holds the pointer
    _bug218_git(r, "config", "filter.lfs.clean", "cut -c 1-100")
    _bug218_git(r, "add", "model.pt")
    rep = check.check_project(r, max_bytes=1024, warn_bytes=512)
    assert rep["ok"] is True and not rep["errors"]

    # added without Git LFS installed, git holds the whole file: GitHub would refuse that push
    _bug218_git(r, "config", "--unset", "filter.lfs.clean")
    _bug218_git(r, "rm", "-q", "-f", "--cached", "model.pt")
    _bug218_git(r, "add", "model.pt")
    rep = check.check_project(r, max_bytes=1024, warn_bytes=512)
    assert [(e["kind"], e["path"], e["size"]) for e in rep["errors"]] == [
        ("too_large", "model.pt", 2048)
    ]
    assert "git lfs install" in rep["lfs_hints"][0]


def test_bug_227_promote_lab_refuses_collisions_and_local_edits(tmp_path, monkeypatch):
    """Was: promote_lab silently overwrote pre-existing files in notebooks/<slug>/, collided
    distinct labs sharing a slug, and clobbered local edits on re-promote."""
    from dlnet.project import explog, promote, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("promo_study", tmp_path, git=True)["path"])

    # Pre-existing user directory without PROMOTED.json is refused
    pre = pdir / "notebooks" / "taken"
    pre.mkdir(parents=True)
    (pre / "example.py").write_text("# user work\n", encoding="utf-8")
    lab_taken = tmp_path / "taken"
    lab_taken.mkdir()
    (lab_taken / "example.py").write_text("# lab\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        promote.promote_lab(pdir, lab_taken)
    assert (pre / "example.py").read_text(encoding="utf-8") == "# user work\n"
    assert explog.read_rows(pdir / "experiments" / "LOG.md") == []  # no experiment for nothing
    (pre / "example.py").rename(pre / "mine.py")  # another file in the folder is no collision
    assert promote.promote_lab(pdir, lab_taken)["created"] is True
    assert (pre / "mine.py").read_text(encoding="utf-8") == "# user work\n"

    # Distinct second lab sharing a slug is refused
    lab1 = tmp_path / "my-lab"
    lab1.mkdir()
    (lab1 / "example.py").write_text("# lab 1\n", encoding="utf-8")
    r1 = promote.promote_lab(pdir, lab1)

    lab2 = tmp_path / "other" / "my_lab"
    lab2.mkdir(parents=True)
    (lab2 / "example.py").write_text("# lab 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already promoted from"):
        promote.promote_lab(pdir, lab2)
    assert (pdir / r1["folder"] / "example.py").read_text(encoding="utf-8") == "# lab 1\n"

    # Local edit in promoted file is not silently overwritten when lab1 changes
    (pdir / r1["folder"] / "example.py").write_text("# local edit\n", encoding="utf-8")
    (lab1 / "example.py").write_text("# lab 1 v2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="edited locally"):
        promote.promote_lab(pdir, lab1)
    copy = pdir / r1["folder"] / "example.py"
    assert copy.read_text(encoding="utf-8") == "# local edit\n"

    # the lab of an older marker (no source), and one that was moved, are still the same lab
    copy.write_text("# lab 1\n", encoding="utf-8")
    marker = copy.with_name("PROMOTED.json")
    state = json.loads(marker.read_text(encoding="utf-8"))
    assert str(tmp_path) not in marker.read_text(encoding="utf-8")
    del state["source"]
    marker.write_text(json.dumps(state), encoding="utf-8")
    assert promote.promote_lab(pdir, lab1)["updated"] == ["example.py"]
    moved = tmp_path / "moved" / "my-lab"
    moved.parent.mkdir()
    lab1.rename(moved)
    assert promote.promote_lab(pdir, moved)["updated"] == []
    (moved / "example.py").write_text("# lab 1 v3\n", encoding="utf-8")
    assert promote.promote_lab(pdir, moved)["updated"] == ["example.py"]


def test_bug_228_prepare_data_verifies_sha256_before_caching(tmp_path):
    """Was: examples/prepare_data.py renamed .part to cache/<name> before verifying sha256,
    poisoning the cache permanently after a corrupt HTTP response."""
    import hashlib
    import http.server
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_data_bug228", Path(__file__).resolve().parents[1] / "examples" / "prepare_data.py"
    )
    assert spec and spec.loader
    prepare_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_data)

    good_bytes = b"correct dataset payload"
    bad_bytes = b"truncated/corrupt payload"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    state = {"serve_bad": True, "asked": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["asked"] += 1
            body = bad_bytes if state["serve_bad"] else good_bytes
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    cache = tmp_path / "cache"
    cache.mkdir()
    try:
        prepare_data.SOURCES["test.bin"] = (f"http://127.0.0.1:{port}/test.bin", good_sha)
        with pytest.raises(SystemExit):
            prepare_data.fetch("test.bin", cache)
        assert list(cache.iterdir()) == []
        state["serve_bad"] = False
        fetched = prepare_data.fetch("test.bin", cache)
        assert fetched.read_bytes() == good_bytes
        asked = state["asked"]
        prepare_data.fetch("test.bin", cache)
        assert state["asked"] == asked  # a good file is not downloaded again
        fetched.write_bytes(bad_bytes)  # what 2.19.1 left behind
        assert prepare_data.fetch("test.bin", cache).read_bytes() == good_bytes

        # the 60 slices of ISBI 2012 have one sha256 together
        prepare_data.ISBI = f"http://127.0.0.1:{port}"
        prepare_data.ISBI_SHA256 = hashlib.sha256(good_bytes * 60).hexdigest()
        state["serve_bad"] = True
        with pytest.raises(SystemExit):
            prepare_data.isbi_files(cache)
        assert not (cache / "isbi").exists()
        state["serve_bad"] = False
        raw = prepare_data.isbi_files(cache)
        assert len(raw) == 60 and (cache / "isbi" / "label_29.png").read_bytes() == good_bytes
        asked = state["asked"]
        assert prepare_data.isbi_files(cache) == raw and state["asked"] == asked
        (cache / "isbi" / "image_0.png").write_bytes(bad_bytes)
        assert prepare_data.isbi_files(cache) == raw
    finally:
        srv.shutdown()
        prepare_data.SOURCES.pop("test.bin", None)


def test_bug_229_remotes_parses_paths_with_spaces(tmp_path):
    """Was: gitops.repo.remotes split `git remote -v` on whitespace and checked parts[2] == '(fetch)',
    dropping any remote whose path contained spaces."""
    from dlnet.gitops import repo

    bare = tmp_path / "my bare remote.git"
    bare.mkdir()
    _bug218_git(bare, "init", "--bare", "-b", "main")
    r = _bug218_init_repo(tmp_path / "repo")
    _bug218_git(r, "remote", "add", "origin", str(bare))
    assert repo.remotes(r) == {"origin": str(bare)}


def test_bug_230_list_conflicts_and_compare_branches_use_z_for_quotes_and_newlines(tmp_path):
    """Was: resolve.list_conflicts and branch.compare_branches omitted -z so git C-quoted filenames
    containing double quotes or newlines."""
    import subprocess

    from dlnet.gitops import branch, resolve

    r = _bug218_init_repo(tmp_path / "repo")
    fn_q = 'my "quoted".txt'
    fn_nl = "line1\nline2.txt"
    for fn in (fn_q, fn_nl):
        (r / fn).write_text("base\n", encoding="utf-8")
    _bug218_git(r, "add", "--", fn_q, fn_nl)
    _bug218_git(r, "commit", "-m", "base")

    _bug218_git(r, "checkout", "-b", "other")
    for fn in (fn_q, fn_nl):
        (r / fn).write_text("other\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "other")

    cmp = branch.compare_branches(r, "main", "other")
    assert set(cmp["files"]) == {fn_q, fn_nl}

    _bug218_git(r, "checkout", "main")
    (r / fn_q).write_text("mine\n", encoding="utf-8")
    _bug218_git(r, "commit", "-am", "mine")
    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    assert resolve.list_conflicts(r) == [fn_q]
    assert resolve.resolve_file(r, fn_q, "mine")["staged"] is True


def test_bug_231_switch_branch_stash_checks_target_before_stashing(tmp_path):
    """Was: branch.switch_branch(..., stash=True) stashed uncommitted work before checking whether
    the target branch existed, wiping the working tree on failure."""
    from dlnet.gitops import branch
    from dlnet.gitops.repo import GitError

    r = _bug218_init_repo(tmp_path / "repo")
    (r / "README.md").write_text("unsaved edits\n", encoding="utf-8")
    with pytest.raises(GitError):
        branch.switch_branch(r, "does-not-exist", stash=True)
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"
    assert branch.stash_list(r) == []

    # Switching to an existing branch with stash=True still works
    branch.create_branch(r, "other", checkout=False)
    res = branch.switch_branch(r, "other", stash=True)
    assert res == {"branch": "other", "stashed": True}
    assert branch.switch_branch(r, "main", stash=True)["stashed"] is False  # nothing to stash
    _bug218_git(r, "stash", "drop")

    # git refuses the switch itself (the branch is checked out elsewhere): the work comes back
    _bug218_git(r, "worktree", "add", str(tmp_path / "wt"), "other")
    (r / "README.md").write_text("unsaved edits\n", encoding="utf-8")
    with pytest.raises(GitError):
        branch.switch_branch(r, "other", stash=True)
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"
    assert branch.stash_list(r) == []
    with pytest.raises(GitError):
        branch.switch_branch(r, "other")

    # a file name is not a branch: `git checkout README.md` threw its edits away
    with pytest.raises(GitError, match="does not exist"):
        branch.switch_branch(r, "README.md")
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"

    # a branch that only a remote has is still created from it
    _bug218_git(r, "update-ref", "refs/remotes/origin/feat", "main")
    _bug218_git(r, "remote", "add", "origin", str(tmp_path / "nowhere"))
    assert branch.switch_branch(r, "feat")["branch"] == "feat"


def test_bug_232_notebook_sync_preserves_unchanged_outputs_and_parses_strings_and_raw(
    tmp_path, monkeypatch
):
    """Was: sync.py_to_ipynb wiped all cell outputs on sync, and parse_percent split triple-quoted
    strings containing '# %%' and turned '# %% [raw]' into code."""
    import types

    from dlnet.notebook import sync

    src = '# %%\ns = """\n# %%\nnot a cell\n"""\n# %% [raw]\nraw text\n'
    cells = sync.parse_percent(src)
    assert [(c.cell_type, c.source) for c in cells] == [
        ("code", 's = """\n# %%\nnot a cell\n"""'),
        ("raw", "raw text"),
    ]
    nb_rendered = sync.render_ipynb_from_percent(src)
    assert nb_rendered["cells"][1]["cell_type"] == "raw"

    nbformat = types.ModuleType("nbformat")
    nbformat.read = lambda fp, as_version=4: json.loads(Path(fp).read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    nbformat.write = lambda nb, fp: Path(fp).write_text(json.dumps(nb), encoding="utf-8")  # type: ignore[attr-defined]
    jupytext = types.ModuleType("jupytext")
    jupytext.read = lambda p, fmt=None: sync.render_ipynb_from_percent(  # type: ignore[attr-defined]
        Path(p).read_text(encoding="utf-8")
    )
    monkeypatch.setitem(sys.modules, "nbformat", nbformat)
    monkeypatch.setitem(sys.modules, "jupytext", jupytext)

    py_f = tmp_path / "example.py"
    nb_f = tmp_path / "example.ipynb"
    py_f.write_text("# %%\nprint(1)\n# %%\nprint(2)\n", encoding="utf-8")
    existing = sync.render_ipynb_from_percent(py_f.read_text(encoding="utf-8"))
    existing["cells"][0]["execution_count"] = 1
    existing["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]
    existing["cells"][1]["execution_count"] = 2
    existing["cells"][1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["2\n"]}]
    nb_f.write_text(json.dumps(existing), encoding="utf-8")

    # Edit only cell 2: cell 1 keeps its output, cell 2's stale output is cleared
    py_f.write_text("# %%\nprint(1)\n# %%\nprint(999)\n", encoding="utf-8")
    sync.py_to_ipynb(py_f, nb_f)
    after = json.loads(nb_f.read_text(encoding="utf-8"))
    assert after["cells"][0]["outputs"] == existing["cells"][0]["outputs"]
    assert after["cells"][0]["execution_count"] == 1
    assert after["cells"][1]["outputs"] == []
    assert after["cells"][1]["execution_count"] is None

    # a new cell in front moves nothing; a file that is no notebook is written anew
    py_f.write_text("# %% [markdown]\n# hi\n# %%\nx = 0\n# %%\nprint(1)\n", encoding="utf-8")
    sync.py_to_ipynb(py_f, nb_f)
    cells = json.loads(nb_f.read_text(encoding="utf-8"))["cells"]
    assert [c.get("execution_count") for c in cells] == [None, None, 1]
    sync.py_to_ipynb(py_f, nb_f)  # and nothing changes when nothing did
    assert json.loads(nb_f.read_text(encoding="utf-8"))["cells"] == cells
    nb_f.write_text("{cut", encoding="utf-8")
    sync.py_to_ipynb(py_f, nb_f)
    assert len(json.loads(nb_f.read_text(encoding="utf-8"))["cells"]) == 3


@pytest.mark.parametrize(
    "line",
    [
        'x = \'it\' + "s"  # don\'t """',
        '!echo """',
        's = """one line"""',
        "s = '\\'\"\"\"'",
        "s = '''a \\''' b'''",
    ],
)
def test_bug_232_quotes_that_do_not_open_a_long_string(line):
    """Was: (nearest legitimate use) a marker after such a line still starts a new cell."""
    from dlnet.notebook import sync

    assert [c.source for c in sync.parse_percent(f"{line}\n# %%\ny = 1\n")] == [line, "y = 1"]


def test_bug_234_project_template_escapes_quotes_in_pyproject_and_init(tmp_path, monkeypatch):
    """Was: skeleton.files interpolated __NAME__ unescaped into pyproject.toml and __init__.py,
    breaking TOML and Python syntax when project name contained double quotes."""
    import ast

    import tomllib

    from dlnet.project import template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    res = template.create_project('my "quoted" study', tmp_path, git=False)
    pdir = Path(res["path"])
    parsed = tomllib.loads((pdir / "pyproject.toml").read_text(encoding="utf-8"))
    assert 'my "quoted" study' in parsed["project"]["description"]
    init_py = pdir / "src" / res["package"] / "__init__.py"
    compile(init_py.read_text(encoding="utf-8"), str(init_py), "exec")

    from dlnet.project import skeleton

    odd = 'a\\N{x} """ \u00e9 \U0001f600'
    files = skeleton.files("pkg", odd, "1")
    tree = ast.parse(files["src/pkg/__init__.py"])
    assert ast.get_docstring(tree, clean=False) == odd + "."
    assert tomllib.loads(files["pyproject.toml"])["project"]["description"].startswith(odd)
    assert files["AGENTS.md"].startswith(f"# {odd}\n")


def test_bug_235_project_check_accepts_explicit_indices_and_handles_corrupt_json(
    tmp_path, monkeypatch
):
    """Was: project.check rejected valid explicit-indices splits.json with empty fractions, and
    crashed with unhandled JSONDecodeError on corrupt manifest.json or run.json."""
    import hashlib
    import subprocess

    from dlnet.project import check, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("idx_study", tmp_path, git=True)["path"])
    indices = {"train": [0, 1, 2], "val": [3], "test": [4]}
    spec = {
        "seed": 0,
        "fractions": {},
        "indices": indices,
        "indices_sha256": hashlib.sha256(
            json.dumps(indices, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    (pdir / "splits" / "splits.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    _bug218_git(pdir, "add", "splits/splits.json")
    _bug218_git(pdir, "commit", "-m", "explicit indices")
    rep = check.check_all(pdir)
    assert rep["ok"] is True, rep["errors"]
    own = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_project.py"]
    ran = subprocess.run(
        [sys.executable, *own], cwd=pdir, capture_output=True, text=True, check=False
    )
    assert ran.returncode == 0, ran.stdout  # the project's own tests agree
    spec["indices"] = {"train": 3}
    (pdir / "splits" / "splits.json").write_text(json.dumps(spec), encoding="utf-8")
    assert "splits_invalid" in {e["kind"] for e in check.check_all(pdir)["errors"]}

    (pdir / "data" / "manifest.json").write_text("{broken", encoding="utf-8")
    rep_m = check.check_all(pdir)
    assert rep_m["ok"] is False and any(e["kind"] == "manifest_malformed" for e in rep_m["errors"])
    (pdir / "data" / "manifest.json").write_text("[]", encoding="utf-8")
    assert "manifest_malformed" in {e["kind"] for e in check.check_all(pdir)["errors"]}

    (pdir / "data" / "manifest.json").write_text('{"version": 1, "files": {}}\n', encoding="utf-8")
    rdir = pdir / "runs" / "E001" / "seed-1"
    rdir.mkdir(parents=True)
    (rdir / "run.json").write_text("{truncated", encoding="utf-8")
    rep_r = check.check_all(pdir)
    assert rep_r["ok"] is False and any(e["kind"] == "run_malformed" for e in rep_r["errors"])


def test_bug_236_worktrees_primary_root_and_deleted_worktree_removal(tmp_path):
    """Was: worktrees.add_worktree nested inside a linked worktree when called from it, and
    remove_worktree fell back to CWD when a worktree folder was already deleted on disk."""
    import shutil

    from dlnet.gitops import worktrees

    r = _bug218_init_repo(tmp_path / "repo")
    wt1 = worktrees.add_worktree(r, "exp1")
    wt2 = worktrees.add_worktree(wt1["path"], "exp2")
    assert not Path(wt2["path"]).is_relative_to(Path(wt1["path"]))
    assert Path(wt2["path"]) == (r / ".dlnet" / "worktree" / "exp2").resolve()

    shutil.rmtree(wt1["path"])
    removed = worktrees.remove_worktree(r, "exp1", force=True)
    assert removed["removed"] == wt1["path"]

    # a new branch still starts where the caller is, not where the primary checkout is
    wt2_path = Path(wt2["path"])
    _bug218_git(wt2_path, "commit", "--allow-empty", "-m", "on exp2")
    wt3 = worktrees.add_worktree(wt2_path, "exp3")
    assert _bug218_git(Path(wt3["path"]), "log", "-1", "--format=%s") == "on exp2\n"
    # a repository without a checkout of its own keeps them in the worktree that asks
    bare = tmp_path / "bare.git"
    _bug218_git(tmp_path, "clone", "-q", "--bare", str(r), str(bare))
    _bug218_git(bare, "worktree", "add", str(tmp_path / "work"), "main")
    got = worktrees.add_worktree(tmp_path / "work", "x1")
    assert Path(got["path"]).parent == (tmp_path / "work" / ".dlnet" / "worktree").resolve()
    assert worktrees.remove_worktree(tmp_path / "work", "x1")["removed"] == got["path"]


def test_bug_237_skills_parse_crlf_and_install_force_over_file(tmp_path):
    """Was: skills.parse failed on CRLF frontmatter and skills_cli.install(..., force=True)
    crashed with FileExistsError when a skill path was an existing regular file."""
    from dlnet import skills, skills_cli

    crlf = "---\r\nname: demo\r\ndescription: A valid skill.\r\n---\r\nBody\r\n"
    parsed = skills.parse(crlf, "demo")
    assert parsed.name == "demo" and parsed.body == "Body\n"

    dest = tmp_path / "skills"
    dest.mkdir()
    (dest / "dlnet-quickstart").write_text("file blocking dir\n", encoding="utf-8")
    with pytest.raises(CliError) as exc:
        skills_cli.install(dest, force=False)
    assert exc.value.error_id == "E-EXISTS"
    installed = skills_cli.install(dest, force=True)
    assert "dlnet-quickstart" in installed and (dest / "dlnet-quickstart" / "SKILL.md").is_file()
    import shutil

    shutil.rmtree(dest / "dlnet-quickstart")
    (dest / "dlnet-quickstart").symlink_to(tmp_path / "gone")
    with pytest.raises(CliError):
        skills_cli.install(dest)
    skills_cli.install(dest, force=True)
    assert (dest / "dlnet-quickstart" / "SKILL.md").is_file()


def test_bug_238_projects_service_revert_empty_repo_and_merge_commit_files(tmp_path, monkeypatch):
    """Was: projects_service.revert failed on a staged file in an empty repo (no HEAD), and
    commit_files returned empty files and diff for merge commits."""
    from dlnet import projects_service
    from dlnet.gitops import project

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    r = _bug218_init_repo(tmp_path / "empty_repo", with_commit=False)
    (r / "first.txt").write_text("hello\n", encoding="utf-8")
    _bug218_git(r, "add", "first.txt")
    project.open_project(r)
    res = projects_service.revert({"path": str(r), "file": "first.txt", "confirm": True})
    assert res["reverted"] == "file" and (r / "first.txt").is_file()

    # Merge commit shows its files and diff
    m = _bug218_init_repo(tmp_path / "merge_repo")
    _bug218_git(m, "checkout", "-b", "feat")
    (m / "b.txt").write_text("from feat\n", encoding="utf-8")
    _bug218_git(m, "add", "b.txt")
    _bug218_git(m, "commit", "-m", "feat")
    _bug218_git(m, "checkout", "main")
    (m / "c.txt").write_text("from main\n", encoding="utf-8")
    _bug218_git(m, "add", "c.txt")
    _bug218_git(m, "commit", "-m", "main2")
    _bug218_git(m, "merge", "--no-ff", "feat", "-m", "merge feat")
    project.open_project(m)
    sha = _bug218_git(m, "rev-parse", "HEAD").strip()
    cf = projects_service.commit_files(m, sha)
    assert cf["files"] == [{"status": "A", "path": "b.txt"}] and "+from feat" in cf["diff"]

    # names as they are, and the new name of a renamed file
    odd = 'c "2"\nnew.txt'
    _bug218_git(m, "mv", "c.txt", odd)
    _bug218_git(m, "commit", "-m", "rename")
    assert projects_service.commit_files(m, "HEAD")["files"] == [{"status": "R", "path": odd}]

    # a new file that is only staged is in no commit: reverting it must not delete it
    (m / "draft.txt").write_text("only copy\n", encoding="utf-8")
    _bug218_git(m, "add", "draft.txt")
    projects_service.revert({"path": str(m), "file": "draft.txt", "confirm": True})
    assert (m / "draft.txt").read_text(encoding="utf-8") == "only copy\n"
    assert _bug218_git(m, "status", "--porcelain") == "?? draft.txt\n"


def test_bug_239_explog_split_skips_pipe_lines_before_table():
    """Was: explog.split raised LogError when any prose line above the table started with '|'."""
    from dlnet.project import explog

    text = f"# Experiment log\n\n| note: see diagram\n\n{explog.HEADER}\n{explog.SEPARATOR}\n"
    head, rows, _tail = explog.split(text)
    assert rows == [] and "| note: see diagram" in head


def test_bug_240_open_example_gitignore_includes_required_entries(tmp_path):
    """Was: open_project.open_example(..., git=True) wrote a .gitignore missing .env and
    .dlnet/worktree/."""
    from dlnet.gitops import check
    from dlnet.notebook import open_project

    dest = tmp_path / "opened_ex"
    open_project.open_example("tabular/sample_classification", dest, git=True)
    rep = check.check_project(dest)
    missing = [w["entry"] for w in rep["warnings"] if w["kind"] == "missing_gitignore"]
    assert missing == []


def test_bug_241_bare_new_project_refuses_overwrite_but_adopts_other_files(tmp_path, monkeypatch):
    """Was: gitops.project.new_project (bare template) silently overwrote existing .gitignore and
    AGENTS.md instead of refusing collisions while still allowing adoption of folders with other
    files."""
    from dlnet.gitops import project
    from dlnet.gitops.repo import GitError

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / ".gitignore").write_text("my_secret_folder/\n", encoding="utf-8")
    (existing / "AGENTS.md").write_text("# Custom user instructions\n", encoding="utf-8")
    with pytest.raises(GitError, match="overwrite"):
        project.new_project(existing, git_init=False)
    assert (existing / ".gitignore").read_text(encoding="utf-8") == "my_secret_folder/\n"

    # Adopting a folder with unrelated user files must still work (and nested extra_files too)
    adopt = tmp_path / "adopt"
    adopt.mkdir()
    (adopt / "my_script.py").write_text("print(1)\n", encoding="utf-8")
    res = project.new_project(adopt, git_init=False, extra_files={"notes/readme.txt": "hi\n"})
    assert (adopt / "my_script.py").read_text(encoding="utf-8") == "print(1)\n"
    assert (adopt / "notes" / "readme.txt").read_text(encoding="utf-8") == "hi\n"
    assert res["name"] == "adopt"


# --------------------------------------------------------------- v2.19.2: zoo, tensor tools (a2)


def _tabm_task_data(task):
    """200 rows with three targets far from zero: linear in the features, or their signs."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)).astype("float32")
    raw = np.stack([X[:, 0] + X[:, 1] + 5.0, X[:, 2] - X[:, 0] + 10.0, X[:, 3] + 2.0], axis=1)
    y = {
        "regression": raw.astype("float32"),
        "multilabel": (raw > raw.mean(0)).astype(int),
        "classification": raw.argmax(1),
    }[task]
    return core.prepare(X, y, task, seed=0)


def _tabm_cfg(task, out_dim, family="tabm", **kw):
    from dlnet.zoo import families

    cfg = {"family": family, "width": 32, "depth": 1, "dropout": 0.0, "lr": 1e-2, "wd": 1e-4,
           "batch": 32, **kw}  # fmt: skip
    return families.complete(cfg, "tabular", (5,), out_dim, task)


def _member_outputs(model, x):
    """(B, k, out) of an ensemble network without dropout: what it returns in training mode."""
    with torch.no_grad():
        return model.train()(x)


@pytest.mark.parametrize("task", ["regression", "multilabel"])
@pytest.mark.parametrize("family", ["tabm", "tabm_plr", "tabm_mini", "tabm_packed"])
def test_bug_242_tabm_predicts_several_targets(family, task):
    """Was: the ensemble head took every output wider than one for class scores and returned log
    probabilities (all <= 0): R^2 = -1.8 with a training loss of 0.004, F1 = 0 for every label."""
    data = _tabm_task_data(task)
    cfg = _tabm_cfg(task, 3, family)
    torch.manual_seed(0)
    tr = core.Trainer(build_model(cfg, 5, 3), data, lr=1e-2, batch=32)
    tr.fit(30)
    ev = tr.evaluate("va")
    assert ev["r2" if task == "regression" else "f1_macro"] > 0.5, ev


def test_bug_242_the_members_are_averaged_as_in_the_tabm_paper():
    """Was: `log_softmax` for all tasks. The official code (yandex-research/tabm, example.ipynb)
    averages the k predictions for regression and the k probabilities for classification."""
    from scipy.special import expit, logit, logsumexp, softmax

    from dlnet.zoo.core import Head

    x = torch.randn(6, 4, 8, generator=torch.Generator().manual_seed(0)) * 3
    for task in ("regression", "multilabel", "classification", None):
        for out in (1, 3):
            torch.manual_seed(1)
            h = Head("seq", (4, 8), out, "ensemble", task=task).double()
            k = _member_outputs(h, x.double()).numpy()
            with torch.no_grad():
                got = h.eval()(x.double()).numpy()
            want = {
                "regression": k.mean(1),
                "multilabel": logit(expit(k).mean(1)),
                "classification": np.log(softmax(k, -1).mean(1)),
            }[task or ("regression" if out == 1 else "classification")]
            if task == "classification" and out == 1:
                want = k.mean(1)  # a single score is no distribution over classes
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
    # the logit of a mean probability stays finite and exact where 1 - p rounds to 0
    h = Head("seq", (2, 1), 1, "ensemble", task="multilabel").eval()
    with torch.no_grad():
        h.weight.copy_(torch.tensor([[[40.0]], [[60.0]]]))
        h.bias.zero_()
        got = float(h(torch.ones(1, 2, 1)))
    assert got == pytest.approx(-(logsumexp([-40.0, -60.0]) - np.log(2)), rel=1e-5)
    with pytest.raises(ValueError, match="task"):
        Head("seq", (4, 8), 3, "ensemble", task="regresion")


def test_bug_242_a_config_without_a_task_still_builds_as_before():
    """Old specs, stored runs and cards have no task: they build, load and predict as they did."""
    from dlnet.zoo import families

    old = families.complete(
        {"family": "tabm", "width": 16, "depth": 1, "dropout": 0.0}, "tabular", (5,), 3
    )
    assert "task" not in old
    m = build_model(old, 5, 3).eval()
    with torch.no_grad():
        p = m(torch.randn(4, 5)).exp().sum(1)
    torch.testing.assert_close(p, torch.ones(4))
    new = build_model(_tabm_cfg("regression", 3, width=16), 5, 3)
    assert list(new.state_dict()) == list(m.state_dict())
    # only the ensemble head needs to know the task: every other config is what it was
    mlp = _tabm_cfg("regression", 3, "mlp")
    assert "task" not in mlp
    # a config completed twice (`tabular_model` does) keeps its task
    assert families.complete(_tabm_cfg("multilabel", 3), "tabular", (5,), 3)["task"] == "multilabel"


@pytest.mark.parametrize("task", ["regression", "multilabel"])
def test_bug_242_generated_and_evolved_ensembles_know_their_task(task):
    """The tabular generator writes the task of the profile, and a child of the evolution (which
    keeps the ensemble head of its parent) inherits it."""
    from dlnet import generate
    from dlnet.zoo import core as zcore
    from dlnet.zoo import motifs, space

    data = _tabm_task_data(task)
    prof = {**plugins.get_plugin("tabular").profile(data), "max_params": 10**7}
    pool = generate.generate(prof, n_per_family=1, seed=0)
    parents = [c for c in pool if c["head"] == "ensemble"]
    assert {c["family"] for c in parents} == {"tabm", "tabm_plr", "tabm_mini", "tabm_packed"}
    assert all(c["task"] == task for c in parents)
    assert not any("task" in c for c in pool if c["head"] != "ensemble")
    lib = motifs.Library()
    lib.add_spec(parents[0]["spec"], 1.0)
    kids = space.offspring(parents, 6, 0, 10**7)
    kids += space.aging_children([(p, 0.5) for p in parents], 3, 2, 1, 10**7)
    kids += space.motif_children(parents, 3, 2, 10**7, lib)
    built = 0
    for kid in kids:
        assert kid["head"] == "ensemble" and kid["task"] == task
        try:
            model = zcore.build_model(kid)
        except ValueError:  # a child without a member axis is dropped by the search
            continue
        assert model.head.task == task
        built += 1
    assert built
    # the stored scores of the wrong aggregation are not found again
    old = {k: v for k, v in parents[0].items() if k != "task"}
    assert search.RunCache.key(old, data, 0, 4) != search.RunCache.key(parents[0], data, 0, 4)


def test_bug_242_hand_written_and_advised_specs_have_no_ensemble_head():
    """`--extra-specs`, the AI advisor and the grammar get the plugin's own head: the members of a
    `tabm` op are pooled before one linear layer, which has nothing to aggregate."""
    from dlnet import advisor

    data = _tabm_task_data("regression")
    plugin = plugins.get_plugin("tabular")
    kind, dims, head = plugin.zoo_input(data)
    spec = {"op": "tabm", "k": 4, "width": 128, "depth": 1, "dropout": 0.0, "init": "normal"}
    out = advisor.validate({"ranking": [], "proposals": [spec]}, [], kind, dims, 3, head,
                           {"lr": [1e-2], "wd": [1e-4], "batch": [32]}, 10**7,
                           np.random.default_rng(0))  # fmt: skip
    (cfg,) = out["proposals"]
    assert cfg["head"] == "cls"
    torch.manual_seed(0)
    model = plugin.build_model(cfg, 5, 3)
    assert model.ensemble_k == 0
    tr = core.Trainer(model, data, lr=1e-2, batch=32)
    tr.fit(30)
    assert tr.evaluate("va")["r2"] > 0.5


def test_bug_242_a_study_variant_keeps_the_task(tmp_path):
    """`dlnet study` rebuilds the network of a stored config.yaml with another spec."""
    from dlnet import standalone

    arch = _tabm_cfg("regression", 3, width=16)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    changed = {**arch, "spec": {"op": "seq", "body": [{"op": "tabm", "k": 4, "width": 8, "depth": 1,
                                                      "dropout": 0.0, "init": "normal"}]}}  # fmt: skip
    (pkg / "config.yaml").write_text(
        json.dumps({"arch": changed, "in_dim": 5, "out_dim": 3, "task": "regression"})
    )
    assert standalone.convert(pkg, log=lambda *_: None)
    model = standalone.load((pkg / "model.py").read_text(encoding="utf-8")).build_model()
    x = torch.randn(4, 5)
    members = _member_outputs(model, x)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(x), members.mean(1))


@pytest.mark.parametrize("task", ["regression", None])
def test_bug_242_a_paper_card_built_into_a_run_takes_its_task(tmp_path, task):
    """A card with `head: ensemble` says nothing about the task; the run it joins does. A run
    config of an older version may have no task: the card builds as before."""
    pytest.importorskip("yaml")
    from dlnet import paper

    (tmp_path / "ens.yaml").write_text(
        "paper: {name: Ens}\ninput: {kind: vec, dims: [5]}\nclasses: 3\nhead: ensemble\n"
        "architecture:\n"
        "  - {id: t, module: tabm, args: {k: 4, width: 8, depth: 1, dropout: 0.0}}\n"
    )
    run, top = tmp_path / "run", tmp_path / "run" / "top1_mlp"
    top.mkdir(parents=True)
    cfg = {"arch": {"input": {"kind": "vec", "dims": [5]}}, "in_dim": 5, "out_dim": 3}
    (top / "config.yaml").write_text(json.dumps({**cfg, **({"task": task} if task else {})}))
    (run / "leaderboard.json").write_text(json.dumps({"top_k": [{"name": "top1_mlp"}]}))
    pkg = paper.build(paper.load(tmp_path / "ens.yaml"), into=run, log=lambda *_: None)
    arch = json.loads((pkg / "config.yaml").read_text())["arch"]
    assert arch.get("task") == task and ("task" in arch) == bool(task)
    from dlnet import standalone

    model = standalone.load((pkg / "model.py").read_text(encoding="utf-8")).build_model()
    x = torch.randn(4, 5)
    k = _member_outputs(model, x)
    want = k.mean(1) if task else torch.softmax(k, -1).mean(1).log()
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(x), want)


@pytest.mark.parametrize("task", ["regression", "multilabel"])
def test_bug_242_the_exported_package_repeats_the_score_of_the_search(tmp_path, monkeypatch, task):
    """A real small design with three targets where only TabM networks compete: the network wins
    with a useful score, and the package (its own model.py and core.py, in a new process) trained
    on the same seed gives the same number."""
    import subprocess

    import pandas as pd

    from dlnet import generate
    from dlnet.zoo import families

    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 5))
    raw = np.stack([X[:, 0] + X[:, 1] + 5.0, X[:, 2] - X[:, 0] + 10.0, X[:, 3] + 2.0], 1)
    y = raw if task == "regression" else (raw > raw.mean(0)).astype(int)
    df = pd.DataFrame(np.hstack([X, y]), columns=[*"abcde", "t1", "t2", "t3"])
    if task == "multilabel":
        df = df.astype({"t1": int, "t2": int, "t3": int})
    df.to_csv(tmp_path / "d.csv", index=False)
    monkeypatch.setattr(families, "TABULAR", ("tabm", "tabm_mini"))
    small = {"width": [32], "depth": [1], "dropout": [0.0], "k": [8]}  # fits 144 training rows
    monkeypatch.setattr(generate, "SPACE", {"tabm": small, "tabm_mini": small})
    monkeypatch.setattr(generate, "TRAIN", {"lr": [1e-2], "wd": [1e-4], "batch": [32]})
    out = tmp_path / "o"
    argv = ["design", "--data", str(tmp_path / "d.csv"), "--target", "t1,t2,t3", "--budget", "160ep",
            "--per-family", "1", "--zoo", "0", "--evolve", "0", "--topk", "1", "--device", "cpu",
            "--amp", "off", "--rungs", "4,12", "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    row = json.loads((out / "leaderboard.json").read_text())["top_k"][0]
    pkg = out / row["name"]
    cfg = json.loads((pkg / "config.yaml").read_text())
    assert cfg["arch"]["head"] == "ensemble" and cfg["arch"]["task"] == cfg["task"] == task
    assert row["test"]["r2" if task == "regression" else "f1_macro"] > 0.5, row["test"]
    code = f"""
import json, torch, core
from model import build_model
cfg = json.load(open("config.yaml"))
X, y, _ = core.load_csv({str(tmp_path / "d.csv")!r}, "t1,t2,t3")
data = core.prepare(X, y, cfg["task"], seed=cfg["split_seed"])
a = cfg["arch"]
torch.manual_seed(0)
model = build_model(a, data["in_dim"], data["out_dim"])
tr = core.Trainer(model, data, lr=a["lr"], wd=a["wd"], batch=a["batch"], seed=0, device="cpu", amp="off")
tr.fit({row["epochs"]})
print("SCORE", json.dumps([tr.evaluate("va")["score"], tr.evaluate("te")["score"]]))
"""
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=pkg, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr[-800:]
    va, te = json.loads(r.stdout.split("SCORE", 1)[1])
    runs = row["runs"]
    assert va == pytest.approx(runs["val"][0], abs=1e-3), (va, runs)
    assert te == pytest.approx(runs["test"][0], abs=1e-3), (te, runs)


LOW = (torch.bfloat16, torch.float16)


@pytest.mark.parametrize("dt", LOW, ids=str)
def test_bug_243_tcl_runs_under_autocast(dt):
    """Was: the second tensordot got the float16 result of the first one and a float32 factor:
    "both inputs should have same dtype", on every GPU run (autocast is on there)."""
    from dlnet.zoo.ops_tensorly import TCL

    torch.manual_seed(0)
    m, x = TCL((16, 8, 8), (8, 4, 4)), torch.randn(2, 16, 8, 8)
    want = m(x)
    with torch.autocast("cpu", dtype=dt):
        y = m(x)
        low = m(x.to(dt))  # what the layer before it hands over
    assert torch.isfinite(low).all() and low.shape == (2, 8, 4, 4)
    torch.testing.assert_close(y.float(), want, atol=0.05, rtol=0.05)
    y.float().sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in m.parameters())
    f1, f2, f3 = m.factor_0, m.factor_1, m.factor_2
    torch.testing.assert_close(want, torch.einsum("bchw,rc,sh,tw->brst", x, f1, f2, f3))


@pytest.mark.parametrize("family", ["sr3_unet", "ddpm_resnet", "dit_sr", "adaln_net"])
def test_bug_244_diffusion_networks_run_in_every_dtype(family):
    """Was: the sinusoidal embedding is float32 and went into the layers of a float16 or float64
    network as it was: "mat1 and mat2 must have the same dtype"."""
    from dlnet.zoo import families, ops_diffusion

    torch.manual_seed(0)
    m = families.build(
        {"family": family, "width": 16, "depth": 1, "dropout": 0.0}, "hsi_diffusion", (7, 8, 8), 3
    )
    x = torch.randn(2, 7, 8, 8)
    for dt in LOW:  # how DLNet trains: this always worked and must go on working
        with torch.autocast("cpu", dtype=dt):
            assert torch.isfinite(m(x)).all()
    with torch.no_grad():
        want = m(x)
        for dt in (torch.float64, torch.float16):
            y = m.to(dt)(x.to(dt))
            assert y.dtype == dt
            torch.testing.assert_close(y.float(), want, atol=0.05, rtol=0.05)
    # the smallest even embedding has one frequency, exp(0) = 1
    e = ops_diffusion.sinusoidal(torch.tensor([0.5]), 2)
    torch.testing.assert_close(e, torch.tensor([[0.5, 0.5]]).sin() * torch.tensor([[1.0, 0.0]])
                               + torch.tensor([[0.0, float(np.cos(0.5))]]))  # fmt: skip


def test_bug_245_gat_in_float16():
    """Was: non-neighbours were masked with -1e9, which float16 cannot hold (sibling of BUG-122)."""
    from dlnet.zoo.ops_graph import GAT

    torch.manual_seed(0)
    m, h = GAT(4, 8, 16, 2), torch.randn(2, 4, 8)
    a = torch.zeros(2, 4, 4)
    a[:, 0, 1] = a[:, 1, 0] = 1.0  # nodes 2 and 3 are isolated
    want = m.nodes(h, a)
    for dt in LOW:
        with torch.autocast("cpu", dtype=dt):
            assert torch.isfinite(m.nodes(h, a)).all()
    out = m.half().nodes(h.half(), a.half())
    torch.testing.assert_close(out.float(), want, atol=0.02, rtol=0.02)


def _fourier_cases():
    from dlnet.zoo import ops_freq as fq

    last, first = torch.randn(2, 4, 4, 8), torch.randn(2, 8, 4, 4)
    return {
        "afno": (fq.AFNO2D(8, 2), last),
        "spectral_conv": (fq.SpectralConv(8, 8, (4, 4), 2), first),
        "fno_block": (fq.FNOBlock(8, (4, 4), 2), first),
        "global_filter": (fq.GlobalFilter(8, (4, 4)), last),
        "spectral_gf": (fq.SpectralGlobalFilter(8), first),
    }


@pytest.mark.parametrize(
    "name", ["afno", "spectral_conv", "fno_block", "global_filter", "spectral_gf"]
)
def test_bug_246_fourier_ops_run_in_every_dtype(name):
    """Was: the input was cast to float32 for the FFT, the learned weights were not: a crash in a
    float16, bfloat16 or float64 network ("expected scalar type ComplexFloat but found ...")."""
    torch.manual_seed(0)
    m, x = _fourier_cases()[name]
    want = m(x)
    for dt in LOW:
        with torch.autocast("cpu", dtype=dt):
            assert torch.isfinite(m(x)).all()
    for dt in (torch.float64, torch.bfloat16, torch.float16):
        m.float()
        state = {k: v.clone() for k, v in m.state_dict().items()}
        y = m.to(dt)(x.to(dt))
        assert y.dtype == dt
        torch.testing.assert_close(y.float(), want, atol=0.1, rtol=0.1)
        m.zero_grad()
        y.float().sum().backward()
        assert all(p.grad is not None and p.grad.dtype == dt for p in m.parameters())
        m.float().load_state_dict(state)


def test_bug_247_hosvd_of_integer_half_and_zero_tensors():
    """Was: M M^T was formed in the dtype of the data: uint8 wrapped around (singular values 95 %
    too small), float16 raised, and a zero tensor got ranks above its own shape."""
    from dlnet import tensor

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(8, 8, 3))
    for dt in (np.uint8, np.int16, np.uint16, np.int64, np.float16):
        a = img.astype(dt)
        for mode in range(3):
            want = np.linalg.svd(tensor.unfold(img.astype(float), mode), compute_uv=False)
            np.testing.assert_allclose(tensor.mode_singular_values(a, mode), want, rtol=1e-6)
        rep, ref = tensor.compress_report(a), tensor.compress_report(img.astype(float))
        assert rep["ranks"] == ref["ranks"]
        assert rep["relative_error"] == pytest.approx(ref["relative_error"], rel=1e-6, abs=1e-9)
        assert rep["error_bound"] == pytest.approx(ref["error_bound"], rel=1e-6, abs=1e-6)
    assert tensor.mode_singular_values(img.astype(np.float32), 0).dtype == np.float32
    zeros = np.zeros((3, 4, 5))
    assert tensor.multilinear_rank(zeros) == [1, 1, 1]
    rep = tensor.compress_report(zeros)
    assert rep["ranks"] == [1, 1, 1] and rep["relative_error"] == 0.0 and rep["stored_fraction"] < 1
    # `energy` = 1 asks for everything; rounding of the cumulated sum must not add a rank
    for seed in range(20):
        T = np.random.default_rng(seed).normal(size=(3, 4, 5))
        assert tensor.multilinear_rank(T, 1.0) == [3, 4, 5]


def test_bug_248_mamba_blocks_run_in_every_dtype():
    """Was: the Mamba-3 state was float32 whatever the network was (float64 raised), and the
    MambaVision scan mixed a float32 A with float16 inputs (float16 raised)."""
    from dlnet.zoo import ops_seq2, ops_v21

    torch.manual_seed(0)
    x = torch.randn(2, 8, 16)
    for m in (ops_v21.Mamba3Block(16, 16, 16), ops_seq2.MambaVisionBlock(16)):
        want = m(x)
        for dt in LOW:
            with torch.autocast("cpu", dtype=dt):
                assert torch.isfinite(m(x)).all()
        for dt in (torch.float64, torch.float16):
            m.float()
            state = {k: v.clone() for k, v in m.state_dict().items()}
            y = m.to(dt)(x.to(dt))
            assert y.dtype == dt
            torch.testing.assert_close(y.float(), want, atol=0.05, rtol=0.05)
            m.float().load_state_dict(state)


def _zero_input_cases():
    from dlnet.zoo import ops_basic, ops_graph2, ops_lib, ops_prim_tensor, ops_pyg, ops_v18, ops_v21

    torch.manual_seed(0)
    r = torch.randn(1, 4, 2, 8)
    a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    agnn, conv = ops_pyg.AGNNConv(3), ops_graph2.full_attention_conv
    norm = ops_prim_tensor._normalize((4,), "vec", 2.0, 1, 1e-12)
    return {
        "sgformer": (torch.nn.Identity(), lambda m, dt: conv(torch.zeros(1, 4, 2, 8).to(dt), r.to(dt), r.to(dt))),
        # 5 x 9 pixels in windows of 7: the padding has a zero key (Swin V2 has no key bias)
        "swin_v2": (ops_lib.WindowAttention(12, [7, 7], [0, 0], heads=3, version=2),
                    lambda m, dt: m(torch.randn(2, 5, 9, 12).to(dt))),
        "agnn": (agnn, lambda m, dt: m.nodes(torch.zeros(1, 3, 4).to(dt), a.to(dt))),
        "rwkv7": (ops_v21.RWKV7Block(16, 2), lambda m, dt: m(torch.zeros(1, 4, 16).to(dt))),
        "escort": (ops_basic.Escort(), lambda m, dt: m(torch.zeros(2, 8).to(dt))),
        "xca": (ops_v18.XCA(8, 2, qkv_bias=False), lambda m, dt: m(torch.zeros(1, 5, 8).to(dt))),
        "normalize": (norm, lambda m, dt: m(torch.zeros(2, 4).to(dt))),
    }  # fmt: skip


@pytest.mark.parametrize(
    "name", ["sgformer", "swin_v2", "agnn", "rwkv7", "escort", "xca", "normalize"]
)
def test_bug_249_zero_vectors_do_not_give_nan_in_float16(name):
    """Was: 1e-12 and 1e-8 are 0 in float16, so 0 / (0 + eps) was NaN. Swin V2 gave NaN for every
    image whose side is not a multiple of the window, under the autocast of a GPU run."""
    m, run = _zero_input_cases()[name]
    for amp in LOW:
        for dt in (torch.float32, torch.float16):  # a float16 input comes from the layer before
            with torch.autocast("cpu", dtype=amp):
                assert torch.isfinite(run(m, dt)).all(), (amp, dt)
    assert torch.isfinite(run(m.half(), torch.float16)).all()


def test_bug_249_the_epsilon_follows_the_dtype_and_float32_is_unchanged():
    from dlnet.zoo import numeric
    from dlnet.zoo.ops_basic import Escort

    x32 = torch.zeros(1)
    assert numeric.safe_eps(x32) == 1e-12 and numeric.safe_eps(x32.double()) == 1e-12
    assert numeric.safe_eps(x32.bfloat16()) == 1e-12  # the exponent range of float32
    assert numeric.safe_eps(x32.half()) == torch.finfo(torch.float16).tiny
    assert numeric.safe_eps(x32.half(), 1e-2) == 1e-2
    x = torch.randn(5, 7, generator=torch.Generator().manual_seed(0))
    assert torch.equal(numeric.normalize(x), torch.nn.functional.normalize(x, dim=-1))
    assert numeric.at_least_float32(x) is x and numeric.at_least_float32(x.half()).dtype == x.dtype
    # large activations: x^2 overflows float16 above 256, the shares are still right
    big = torch.tensor([[300.0, 300.0, 0.0]])
    torch.testing.assert_close(Escort()(big.half()), torch.tensor([[0.5, 0.5, 0.0]]).half())


def test_bug_250_masked_softmax_of_very_negative_scores():
    """Was: entries outside the mask were filled with finfo.min / 2, which is above a valid float16
    score of -40000: they took all the weight and every neighbour got 0."""
    from dlnet.zoo import numeric, ops_pyg

    mask = torch.tensor([[[True, True, False], [False, False, False]]])
    e = torch.tensor([[[-40000.0, -40000.0, 0.0], [1.0, 2.0, 3.0]]])
    want = torch.tensor([[[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]])
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        x = e.clone().to(dt).requires_grad_()
        w = numeric.masked_softmax(x, mask, 2)
        torch.testing.assert_close(w, want.to(dt))
        (w * torch.arange(3)).sum().backward()  # an empty row must not poison the gradient
        assert torch.isfinite(x.grad).all()
    a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    torch.manual_seed(0)
    m, h = ops_pyg.TransformerConv(3, 4, 4, 2, concat=True, beta=False), torch.randn(1, 3, 4)
    for dt in LOW:
        with torch.autocast("cpu", dtype=dt):
            assert torch.isfinite(m.nodes(h, a)).all()


def test_bug_251_sgformer_on_a_graph_with_one_node():
    """Was: with one node and q = -k the denominator q.k + N is 0: NaN. The quotient is v for every
    other q and k of a one-node graph, so v is its limit."""
    from dlnet.zoo.ops_graph2 import full_attention_conv

    q, v = torch.ones(1, 1, 1, 4), torch.tensor([[[[1.0, -2.0, 3.0, 0.5]]]])
    k = (-q).requires_grad_()
    out = full_attention_conv(q, k, v)
    torch.testing.assert_close(out, v)
    out.sum().backward()
    assert torch.isfinite(k.grad).all()
    for near in (0.5, -0.9, 2.0):
        torch.testing.assert_close(full_attention_conv(q, q * near, v), v)
    for dt in LOW:
        with torch.autocast("cpu", dtype=dt):
            assert torch.isfinite(full_attention_conv(q, -q, v)).all()


def test_bug_252_tensor_lora_rank_and_a_second_adapter():
    """Was: rank 0 ended in ZeroDivisionError. Adapting an adapted model a second time stacks a
    second delta (the first is frozen), but `merge_tensor_lora` raised AttributeError after it, and
    so did the forward pass of the kronecker format."""
    from torch import nn

    from dlnet import tensor_lora as tl

    for kw in ({"rank": 0}, {"rank": -1}, {"fmt": "kronecker", "n": 0}):
        with pytest.raises(ValueError, match="at least 1"):
            tl.TensorLoRALinear(nn.Linear(8, 8), **kw)
    assert tl.TensorLoRALinear(nn.Linear(8, 8), rank=1).n_trainable() == 16
    assert tl.TensorLoRALinear(nn.Linear(8, 8), fmt="kronecker", rank=1, n=1).n_trainable() == 17
    x = torch.randn(3, 8)
    for fmt in ("lora", "tt", "tr", "kronecker"):
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4, bias=False))
        for _ in range(2):
            tl.apply_tensor_lora(m, fmt=fmt, rank=2)
            with torch.no_grad():
                for p in m.parameters():
                    if p.requires_grad:
                        p.add_(0.1 * torch.randn_like(p))
        want = m(x)
        want.sum().backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
        tl.merge_tensor_lora(m)
        assert type(m[0]) is nn.Linear and type(m[2]) is nn.Linear
        assert len(m.state_dict()) == 3
        torch.testing.assert_close(m(x), want)


def test_bug_253_builders_refuse_what_cannot_run():
    """Was: these configurations passed the builder and ended in a torch error at the first batch.
    Each refusal is tested next to the nearest configuration that must work."""
    from dlnet.zoo import OPS, ops_static

    sdta = {"heads": 4, "expand": 2.0, "pos_emb": False, "ls": 1e-6}
    cnn = {"expansion": 2.0, "kernel": 3}
    mixer = {"d_model": 8, "e_layers": 1, "down_layers": 1, "dropout": 0.0}
    xer = {"patch_len": 8, "e_layers": 1, "dropout": 0.0}
    for name, kind, dims, bad, good in (
        ("sdta_block", "map", (8, 8, 8), {**sdta, "scales": 1}, {**sdta, "scales": 2}),
        ("gated_cnn_block", "map", (1, 8, 8), {**cnn, "conv_ratio": 0.5}, {**cnn, "conv_ratio": 1.0}),
        ("dlinear", "ser", (4, 16), {"moving_avg": 4, "individual": 0}, {"moving_avg": 5, "individual": 0}),
        ("dlinear", "ser", (4, 16), {"moving_avg": 0, "individual": 0}, {"moving_avg": 1, "individual": 0}),
        ("timemixer", "ser", (4, 16), {**mixer, "moving_avg": 4}, {**mixer, "moving_avg": 3}),
        ("timexer", "ser", (4, 16), {**xer, "d_model": 15, "heads": 1}, {**xer, "d_model": 14, "heads": 1}),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=name):
            OPS[name].build(dims, kind, **bad)
        assert torch.isfinite(OPS[name].build(dims, kind, **good)(torch.randn(2, *dims))).all()
    for scale, size, want in (([2, 2], [6, 6], 6), ([2, 2], None, 8), (2, [6, 6], 6), (None, 6, 6)):
        up = OPS["upsample"].build(
            (4, 4, 4), "map", scale=scale, size=size, mode="bilinear", align_corners=False
        )
        assert up(torch.randn(2, 4, 4, 4)).shape == (2, 4, want, want)
    src = [{"shape": [1, 4, 1], "dtype": "float32", "learned": True}]
    for step, want in (({"axis": None}, (4,)), ({}, (4,)), ({"axis": 0}, (4, 1))):
        assert ops_static.StaticExpr(src, [{"op": "squeeze", "in": [0], **step}])().shape == want


def test_bug_254_a_causal_convolution_of_width_one_is_applied():
    """Was: with k = 1 (no padding to cut off) the layer returned its input, its weights were dead."""
    from dlnet.zoo.ops_seq2 import CausalConv1d

    x = torch.randn(2, 5, 8)
    for k in (1, 4):
        m = CausalConv1d(8, k)
        y = m(x)
        want = torch.zeros_like(x)
        for t in range(5):
            for j in range(k):
                if t - j >= 0:
                    want[:, t] += m.conv.weight[:, 0, k - 1 - j].detach() * x[:, t - j]
        torch.testing.assert_close(y, want + m.conv.bias)
        y.sum().backward()
        assert m.conv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("name", ["spectral_conv", "fno_block"])
def test_bug_254_fourier_layers_refuse_an_axis_of_length_one(name):
    """Was: on an axis of length 1 the low and the high frequencies are the same entry; as in the
    original fourier_2d.py the later weights overwrite the earlier ones, so half of them were dead.
    The operator stays as published, the builder refuses the useless shape."""
    from dlnet.zoo import OPS

    kw = {"modes": 2, "out": 0} if name == "spectral_conv" else {"modes": 2}
    for kind, dims in (("map", (4, 1, 8)), ("vol", (4, 4, 1, 4)), ("vol", (4, 1, 4, 4))):
        with pytest.raises(ValueError, match="length 1"):
            OPS[name].build(dims, kind, **kw)
    for kind, dims in (
        ("map", (4, 2, 8)),
        ("map", (4, 8, 1)),
        ("ser", (4, 1)),
        ("vol", (4, 2, 2, 1)),
    ):
        m = OPS[name].build(dims, kind, **kw)
        m(torch.randn(2, *dims)).square().sum().backward()
        assert all(p.grad.abs().sum() > 0 for p in m.parameters()), (kind, dims)


def test_bug_255_combinators_refuse_settings_that_give_nan():
    """Was: top-0 of a mixture of experts (a softmax over nothing) and stochastic depth with
    probability 1 (0 / 0) were built, and every output in training was NaN."""
    from dlnet.zoo import core as zcore

    act = {"op": "linear_act", "out": 16, "act": "relu"}

    def build(node):
        return zcore.build_model(
            {"spec": node, "input": {"kind": "vec", "dims": [16]}, "out_dim": 2, "head": "none"}
        ).train()

    moe = {"op": "moe", "experts": {"n": 2, "body": act}}
    res = {"op": "res", "body": act}
    for bad in ({**moe, "mode": "topk", "k": 0}, {**moe, "mode": "topk", "k": -1},
                {**res, "drop_path": 1.0}, {**res, "drop_path": -0.1}):  # fmt: skip
        with pytest.raises(ValueError, match="top-k|drop_path"):
            build(bad)
    x = torch.randn(8, 16)
    for good in ({**moe, "mode": "topk", "k": 1}, {**moe, "mode": "topk", "k": 5}, {**moe, "k": 0},
                 {**res, "drop_path": 0.9}, res):  # fmt: skip
        assert torch.isfinite(build(good)(x)).all()


def test_bug_255_pair_indices_move_with_the_network():
    """Was: the pair indices of `pair_dots` and `fm_interaction` were plain attributes: they stayed
    on the CPU when the network went to another device."""
    from dlnet.zoo.ops_graph import PairDots
    from dlnet.zoo.ops_vec import FMInteraction

    for m, x in (
        (PairDots(4, False), torch.randn(2, 4, 3)),
        (FMInteraction(4, 3, True), torch.randn(2, 4)),
    ):
        want, keys = m(x).shape, list(m.state_dict())
        assert "i" not in keys and "j" not in keys  # stored weights keep loading
        m.to("meta")
        assert m.i.device.type == m.j.device.type == "meta"
        assert m(x.to("meta")).shape == want
        m.double()  # a dtype change leaves integer indices alone
        assert m.i.dtype == torch.int64


# ================================================================ 2.19.1 bug hunt: vision and HSI ops (BUG-294..301)
def _zoo_map(spec, dims):
    from dlnet.zoo import core as zcore

    torch.manual_seed(0)
    return zcore._build(spec, "map", dims)[0].eval()


@pytest.mark.parametrize(
    ("dims_in", "out", "s", "params"),
    [(24, 24, 1, 5_232), (24, 48, 1, 10_464), (24, 48, 2, 10_464), (24, 16, 1, 3_488)],
)
def test_bug_294_fused_mbconv_with_expand_1_has_the_width_of_the_spec(dims_in, out, s, params):
    """Was: with expand 1 the block kept the input width, whatever `out` said.

    torchvision 0.29.2 models/efficientnet.py FusedMBConv: without expansion the block is one
    Conv2dNormActivation(input_channels, out_channels, kernel, stride): out * (in * 9 + 2) weights."""
    from dlnet.zoo import core as zcore

    spec = {"op": "fused_mbconv", "out": out, "expand": 1, "s": s}
    info = zcore.check(spec, "map", (dims_in, 8, 8))
    assert info["dims"] == (out, 8 // s, 8 // s) and info["params"] == params
    m = _zoo_map(spec, (dims_in, 8, 8))
    assert m(torch.randn(2, dims_in, 8, 8)).shape == (2, out, 8 // s, 8 // s)
    assert [k for k, _ in m.named_parameters()] == ["f.0.0.weight", "f.0.1.weight", "f.0.1.bias"]
    # with the squeeze layer the widths still agree
    zcore.check({**spec, "se": 1}, "map", (dims_in, 8, 8))


def test_bug_295_fused_mbconv_with_expand_1_has_the_residual_of_the_original():
    """Was: `res` also asked for expand != 1, so the first stage of EfficientNetV2-S had no skips.

    torchvision 0.29.2: use_res_connect = stride == 1 and input_channels == out_channels."""
    x = torch.randn(2, 24, 8, 8)
    for expand, out, s, residual in (
        (1, 24, 1, True), (4, 24, 1, True), (1, 48, 1, False), (1, 24, 2, False), (4, 48, 1, False),
    ):  # fmt: skip
        m = _zoo_map({"op": "fused_mbconv", "out": out, "expand": expand, "s": s}, (24, 8, 8))
        for p in m.parameters():
            torch.nn.init.zeros_(p)
        y = m(x)
        assert torch.equal(y, x if residual else torch.zeros_like(y)), (expand, out, s)


def test_bug_296_efficientvit_block_trains_under_fp16_autocast():
    """Was: autocast took the linear attention back to float16, where its eps 1e-15 is 0: 0 / 0."""
    from dlnet.zoo import core as zcore

    torch.manual_seed(0)
    x, y = torch.randn(64, 3, 16, 16), torch.randint(0, 3, (64,))
    data = {"Xtr": x, "ytr": y, "task": "multiclass", "shape": (3, 16, 16)}
    spec = {"op": "seq", "body": [{"op": "conv_bn_act", "out": 16}, {"op": "efficientvit_block"}]}
    inp = {"kind": "map", "dims": (3, 16, 16)}
    model = zcore.build_model({"spec": spec, "input": inp, "out_dim": 3})
    trainer = core.Trainer(model, data, batch=16, device="cpu", amp="fp16")
    trainer.fit(1)
    assert np.isfinite(trainer.last_train_loss)
    block = _zoo_map({"op": "efficientvit_block"}, (16, 16, 16))
    z = torch.randn(2, 16, 16, 16)
    with torch.no_grad():
        want = block(z)
        with torch.autocast("cpu", dtype=torch.float16):
            got = block(z)
    assert torch.allclose(got.float(), want, atol=0.02 * float(want.abs().max()))


@pytest.mark.parametrize(
    "body",
    [
        [{"op": "norm", "norm": "group"}],
        [{"op": "segres_block"}],
        [{"op": "mambahsi_block", "token_num": 4, "group_num": 4}],
        [{"op": "mambahsi_plus_block", "token_num": 4, "group_num": 4}],
    ],
    ids=["norm", "segres", "mambahsi", "mambahsi_plus"],
)
def test_bug_297_group_norm_on_a_1x1_map_takes_one_sample(body):
    """Was: a spec that passes `check` raised for one sample when a group has a single value."""
    from dlnet import standalone
    from dlnet.zoo import core as zcore

    c = 4 if "mamba" in body[0]["op"] else 8
    spec = {"op": "seq", "body": [{"op": "conv_bn_act", "out": c}, *[{"op": "pool"}] * 3, *body]}
    zcore.check(spec, "map", (3, 8, 8))
    m, x = _zoo_map(spec, (3, 8, 8)), torch.randn(2, 3, 8, 8)
    both = m(x)
    assert both.shape == (2, c, 1, 1)
    assert torch.allclose(m(x[:1]), both[:1], atol=1e-4)  # one sample = the same sample in a batch
    cfg = {"spec": spec, "input": {"kind": "map", "dims": [3, 8, 8]}, "head": "cls", "out_dim": 2}
    text, _ = standalone.verified_source(cfg, 2)  # the exported model.py too
    assert standalone.load(text).build_model().eval()(x[:1]).shape == (1, 2)


def test_bug_297_the_fpn_decoder_and_the_one_channel_layer_norm_take_one_sample():
    """Was: the same refusal in the FPN decoder and in `norm: layer` of a single channel."""
    from dlnet.zoo.dense import GNReLU, GroupNorm

    assert GNReLU(8, 8).eval()(torch.randn(1, 8, 1, 1)).shape == (1, 8, 1, 1)
    assert _zoo_map({"op": "norm", "norm": "layer"}, (1, 1, 1))(torch.ones(1, 1, 1, 1)).item() == 0
    ours, theirs = GroupNorm(4, 8), torch.nn.GroupNorm(4, 8)
    x = torch.randn(3, 8, 5, 5)
    assert torch.equal(ours(x), theirs(x)) and list(ours.state_dict()) == ["weight", "bias"]


def test_bug_298_the_mobilenetv3_squeeze_width_follows_make_divisible():
    """Was: round(v / 8) * 8 (half to even, no 90 % rule): 16 instead of 24 for 72 channels.

    Reference: _make_divisible(expanded // 4, 8) of torchvision 0.29.2 (models/_utils.py, called in
    models/mobilenetv3.py InvertedResidual); the numbers below are its return values."""
    expected = {16: 8, 24: 8, 32: 8, 48: 16, 64: 16, 72: 24, 80: 24, 96: 24, 120: 32, 144: 40,
                160: 40, 192: 48, 240: 64, 256: 64, 384: 96, 480: 120, 576: 144}  # fmt: skip
    got = {}
    for mid in expected:
        m = _zoo_map(
            {"op": "mbconv", "out": 16, "expand": 1, "se": 1, "act": "hswish"}, (mid, 4, 4)
        )
        got[mid] = next(k for k in m.modules() if type(k).__name__ == "SE").f[0].out_channels
    assert got == expected


@pytest.mark.parametrize("dtype", ["float64", "float16"])
def test_bug_299_synflow_scores_the_fahm_family(dtype):
    """Was: FGEM forced float32 on its input, a float64 model (SynFlow) raised a dtype error."""
    from dlnet import proxies
    from dlnet.zoo import core as zcore

    cfg = {"spec": {"op": "fahm", "size": "tiny"}, "input": {"kind": "map", "dims": (30, 7, 7)}}
    torch.manual_seed(0)
    model = zcore.build_model({**cfg, "out_dim": 3})
    score = proxies.synflow(model, (30, 7, 7))
    assert isinstance(score, float) and np.isfinite(score)
    from dlnet.zoo.ops_hsi import FGEM

    torch.manual_seed(0)
    m, x = FGEM(8, 16).eval(), torch.randn(2, 8, 7, 7)
    want, kind = m(x), getattr(torch, dtype)
    got = m.to(kind)(x.to(kind))
    assert got.dtype == kind and torch.allclose(got.float(), want, atol=1e-2)


@pytest.mark.parametrize("op", ["spectral_msab", "cse", "fuse_cross_attn"])
def test_bug_300_spectral_attention_of_an_empty_tile_is_finite_in_fp16(op):
    """Was: the eps 1e-12 of F.normalize is 0 in float16, so zero queries gave 0 / 0 = NaN."""
    from dlnet.zoo.ops_hsisr_cst import CSE
    from dlnet.zoo.ops_hsisr_fusion import FuseCrossAttn

    torch.manual_seed(0)
    if op == "spectral_msab":
        m, x = _zoo_map({"op": "spectral_msab"}, (16, 8, 8)), torch.zeros(1, 16, 8, 8)
    elif op == "cse":
        m, x = CSE(16, 2, 1).eval(), torch.zeros(1, 16, 8, 8)
    else:
        m, x = FuseCrossAttn(16, 4, 2, 16).eval(), torch.zeros(1, 20, 8, 8)
    if op != "spectral_msab":  # only their biases kept the queries away from 0
        for k, p in m.named_parameters():
            if k.endswith("bias"):
                torch.nn.init.zeros_(p)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        assert torch.isfinite(m(x)).all()


def test_bug_300_the_expert_load_of_a_silent_noise_gate_is_finite_in_fp16():
    """Was: clamp_min(1e-9) is clamp_min(0) in float16: 0 / 0 when the noise gate underflows."""
    from dlnet.zoo.ops_hsicls import noisy_load

    clean = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float16)
    load = noisy_load(clean, clean, torch.zeros_like(clean), torch.tensor([[0]]), 1)
    assert load.tolist() == [[0.5, 0.5, 0.0]]  # a tie with the threshold is a coin toss
    std = torch.full((1, 3), 0.5)
    assert torch.equal(
        noisy_load(clean.float(), clean.float(), std, torch.tensor([[0]]), 1),
        0.5 * (1 + torch.erf(torch.tensor([[0.0, 0.0, -2.0]]) / 2**0.5)),
    )


def test_bug_301_axial_rotary_positions_survive_a_dtype_conversion():
    """Was: `cis` was a complex buffer, `.to(dtype)` dropped its imaginary part."""
    import copy
    import warnings

    m = _zoo_map({"op": "rope_vit_block", "mode": "axial"}, (16, 8, 8))
    assert not any(k.endswith("cis") for k in m.state_dict())
    with torch.no_grad():
        m.gamma_1.fill_(1.0)
    x = torch.randn(2, 16, 8, 8)
    want = m(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(copy.deepcopy(m).to(torch.float32)(x), want)
        assert torch.allclose(
            copy.deepcopy(m).to(torch.float64)(x.double()).float(), want, atol=1e-5
        )
        half = copy.deepcopy(m).to(torch.float16)
        assert torch.allclose(half(x.half()).float(), want, atol=2e-2)
        assert torch.equal(half.float().freqs_cis(), m.freqs_cis())  # float16 loses no position


# --------------------------- BUG-199..217: Paper import, vendor, toolbox & figures


def _fcls_problems():
    """Random unmixing problems: independent, nearly collinear and too many endmembers."""
    rng = np.random.default_rng(199)
    for i in range(300):
        p, b = int(rng.integers(1, 7)), int(rng.integers(3, 12))
        em = rng.uniform(0.0, 1.0, size=(p, b))
        if i % 3 == 1 and p > 2:  # one endmember almost on the line between two others
            em[1] = 0.5 * em[0] + 0.5 * em[2] + 10.0 ** -rng.integers(2, 7) * rng.normal(size=b)
        if i % 10 == 2 and p > 1:
            em[-1] = em[0]  # twice the same spectrum
        yield em, rng.uniform(-0.2, 1.4, size=b)


def test_bug_199_fcls_is_the_constrained_optimum():
    """Was: hsi.fcls removed the most negative endmember and never let it back in, so 1 of 10
    scenes got abundances that are not the least-squares solution."""
    from itertools import combinations

    from scipy.optimize import nnls

    from dlnet.toolbox import hsi

    def loss(em, a, y):
        return float(np.sum((em.T @ a - y) ** 2))

    for em, y in _fcls_problems():
        p = em.shape[0]
        a = hsi.fcls(y[None, None], em)[0, 0]
        assert a.min() >= 0.0 and abs(a.sum() - 1.0) < 1e-9
        got = loss(em, a, y)
        # exact reference: the best feasible least-squares solution over every support
        best = np.inf
        for size in range(1, p + 1):
            for sup in combinations(range(p), size):
                d = (em[list(sup[1:])] - em[sup[0]]).T
                w = np.linalg.lstsq(d, y - em[sup[0]], rcond=None)[0]
                full = np.zeros(p)
                full[list(sup)] = [1.0 - w.sum(), *w]
                if full.min() >= 0.0:
                    best = min(best, loss(em, full, y))
        assert got <= best * (1 + 1e-9) + 1e-12, (em, y)
        # scipy: NNLS with the sum constraint as a heavy extra row (Heinz & Chang 2001, eq. 13-14)
        heavy = 1e4
        ref = nnls(np.vstack([em.T, np.full((1, p), heavy)]), np.append(y, heavy))[0]
        assert abs(got - loss(em, ref / ref.sum(), y)) < 1e-5
        # KKT: no endmember outside the support would lower the residual
        grad = em @ (em.T @ a - y)
        assert np.all(grad >= a @ grad - 1e-9)


def test_bug_199_fcls_does_not_depend_on_the_unit_and_keeps_easy_pixels():
    """Was: the thresholds of hsi.fcls were absolute, so digital numbers and reflectance differed."""
    from dlnet.toolbox import hsi

    rng = np.random.default_rng(0)
    em = rng.uniform(size=(5, 20))
    cube = rng.uniform(size=(6, 7, 20))
    ref = hsi.fcls(cube, em)
    assert (ref == 0.0).any() and (ref > 0.0).sum(axis=2).max() > 1
    for unit in (1e-4, 1e4):
        assert np.allclose(hsi.fcls(cube * unit, em * unit), ref, atol=1e-8)
    truth = rng.dirichlet(np.ones(5), size=(4, 4))  # a noiseless mixture is recovered
    assert np.allclose(hsi.fcls(truth @ em, em), truth, atol=1e-10)
    cube[1, 2, 3] = np.nan  # a no-data pixel is NaN and does not touch the others
    got = hsi.fcls(cube, em)
    assert np.isnan(got[1, 2]).all() and np.isfinite(got).all(axis=2).sum() == 6 * 7 - 1
    got[1, 2] = ref[1, 2]
    assert np.allclose(got, ref)


class _Fwd(torch.nn.Module):
    """A network whose forward is a function of (self, x); the layers are given by name."""

    def __init__(self, fn, **parts):
        super().__init__()
        for k, v in parts.items():
            setattr(self, k, v)
        self.fn = fn

    def forward(self, x):
        return self.fn(self, x)


def _rebuild(fn, kind, dims, classes=3, **parts):
    from dlnet.paper_import import rebuild_check

    torch.manual_seed(0)
    return rebuild_check(_Fwd(fn, **parts).eval(), kind, dims, classes=classes)


def _lin(i, o):
    return torch.nn.Linear(i, o)


def _par(*shape):
    return torch.nn.Parameter(torch.randn(*shape) + 0.1)


_F = torch.nn.functional
_CONV = {"c": lambda: torch.nn.Conv2d(3, 4, 3, padding=1), "h": lambda: _lin(4, 3)}
_TWO = {"a": lambda: _lin(8, 8), "b": lambda: _lin(8, 8), "h": lambda: _lin(8, 3)}
_ONE = {"a": lambda: _lin(8, 8), "h": lambda: _lin(8, 3)}
_HEAD = {"h": lambda: _lin(8, 3)}


@pytest.mark.parametrize(
    "fn, kind, dims, parts",
    [
        (lambda m, x: m.h(torch.add(m.a(x), m.b(x), alpha=0.5)), "vec", [8], _TWO),
        (lambda m, x: m.h(torch.sub(m.a(x), other=m.b(x), alpha=0.25)), "vec", [8], _TWO),
        (lambda m, x: m.h(torch.rsub(m.a(x), m.b(x), alpha=3)), "vec", [8], _TWO),
        (lambda m, x: m.h(torch.rsub(m.a(x), 2.0, alpha=3)), "vec", [8], _ONE),
        (lambda m, x: m.h(torch.sub(m.a(x), 2.0, alpha=3)), "vec", [8], _ONE),
        (lambda m, x: m.h(m.a(x).add_(m.b(x), alpha=0.5)), "vec", [8], _TWO),
        (lambda m, x: m.h(torch.add(x, m.p, alpha=0.5)), "vec", [8], {"p": lambda: _par(1, 8), **_HEAD}),
        (lambda m, x: m.h(_F.max_pool2d(m.c(x), 3, 1, 1, 2).mean((2, 3))), "map", [3, 9, 9], _CONV),
        (lambda m, x: m.h(_F.max_pool2d(m.c(x), 3, 1, 1, dilation=(1, 2)).mean((2, 3))), "map", [3, 9, 9], _CONV),
        (lambda m, x: m.h(_F.avg_pool2d(m.c(x), 2, divisor_override=3).mean((2, 3))), "map", [3, 8, 8], _CONV),
        (lambda m, x: m.h(_F.interpolate(m.c(x), scale_factor=1.3, mode="bilinear", recompute_scale_factor=True)
                          .square().mean((2, 3))), "map", [3, 7, 7], _CONV),
        (lambda m, x: m.h(_F.interpolate(m.c(x), size=(4, 4), antialias=False).mean((2, 3))), "map", [3, 8, 8], _CONV),
        (lambda m, x: m.h(x.std(1, False)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(x.std(1, True)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(x.var(1, False, True).squeeze(1)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(x.var(1, correction=2)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(x.mean(axis=1, keepdims=True).squeeze(1)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(torch.cat([x, x], axis=1).mean(1)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(_F.softmax(x, dim=-1, dtype=torch.float32)), "vec", [8], _HEAD),
        (lambda m, x: m.h(torch.softmax(x, -1, torch.float32)), "vec", [8], _HEAD),
        (lambda m, x: m.h(x.flip(-1)), "vec", [8], _HEAD),
        (lambda m, x: m.h(x.flip(1, 2)[:, 0]), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(torch.flip(x, dims=[1]).cumsum(1)[:, 0]), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(x + _F.relu(x, inplace=True)), "vec", [8], _HEAD),
        (lambda m, x: m.h(x + m.r(x)), "vec", [8], {"r": lambda: torch.nn.ReLU(inplace=True), **_HEAD}),
        (lambda m, x: m.h((x + torch.zeros((x.shape[0], 8), dtype=torch.float64)).float()), "vec", [8], _HEAD),
        (lambda m, x: m.h(_F.scaled_dot_product_attention(query=x, key=x, value=x).mean(1)), "seq", [6, 8], _HEAD),
        (lambda m, x: m.h(m.l(x, torch.zeros((1, x.size(0), 8)).to(x.device))[0].mean(1)), "seq", [6, 8],
         {"l": lambda: torch.nn.GRU(8, 8, batch_first=True), **_HEAD}),
        (lambda m, x: m.h(m.l(x, (torch.zeros(1, len(x), 8), torch.zeros(1, len(x), 8)))[0].mean(1)), "seq", [6, 8],
         {"l": lambda: torch.nn.LSTM(8, 8, batch_first=True), **_HEAD}),
        (lambda m, x: m.h(m.t(query=x, key=x, value=x)[0].mean(1)), "seq", [6, 8],
         {"t": lambda: torch.nn.MultiheadAttention(8, 2, batch_first=True), **_HEAD}),
        (lambda m, x: m.h(x + (m.p.to(torch.float32) * m.i.float()).sum(0, keepdim=True)), "vec", [8],
         {"p": lambda: _par(5, 8), "i": lambda: torch.nn.Buffer(torch.arange(8)), **_HEAD}),
        (lambda m, x: m.h(x + _F.interpolate(m.p, scale_factor=1.4, mode="linear", recompute_scale_factor=True)[0]),
         "vec", [8], {"p": lambda: _par(1, 1, 6), **_HEAD}),
    ],
)  # fmt: skip
def test_bug_200_paper_import_keeps_every_option(fn, kind, dims, parts):
    """Was: alpha, dilation, divisor_override, a positional `unbiased` and other options were
    dropped without a word, and the card computed something else."""
    res = _rebuild(fn, kind, dims, **{k: v() for k, v in parts.items()})
    assert res["level"] == "B", res


@pytest.mark.parametrize(
    "fn, kind, dims, parts, named",
    [
        (lambda m, x: m.h(_F.interpolate(m.c(x), size=(4, 4), mode="bilinear", antialias=True).mean((2, 3))),
         "map", [3, 8, 8], _CONV, "antialias"),
        (lambda m, x: m.h(x.sum(1, dtype=torch.float64).float()), "seq", [6, 8], _HEAD, "dtype"),
        (lambda m, x: m.h(torch.softmax(x, -1, torch.float64).float()), "vec", [8], _HEAD, "dtype"),
        (lambda m, x: m.h(torch.round(x, decimals=1)), "vec", [8], _HEAD, "decimals"),
        (lambda m, x: m.h(x.var(1, correction=0.5)), "seq", [6, 8], _HEAD, "correction"),
        (lambda m, x: m.h(x / x.std(False)), "vec", [8], _HEAD, "every axis"),
        (lambda m, x: m.h(torch.roll(x, 1)), "vec", [8], _HEAD, "every axis"),
        (lambda m, x: m.h(x.view(torch.int32).float()), "vec", [8], _HEAD, "int32"),
        (lambda m, x: m.h(torch.clamp(x, min=x.mean(1, keepdim=True))), "vec", [8], _HEAD, "tensor as its min"),
        (lambda m, x: m.h(m.t(x, x, x, None, True, torch.zeros(6, 6))[0].mean(1)), "seq", [6, 8],
         {"t": lambda: torch.nn.MultiheadAttention(8, 2, batch_first=True), **_HEAD}, "attn_mask"),
        (lambda m, x: m.h(m.t(x, x, x, torch.zeros(2, 6, dtype=torch.bool))[0].mean(1)), "seq", [6, 8],
         {"t": lambda: torch.nn.MultiheadAttention(8, 2, batch_first=True), **_HEAD}, "key_padding_mask"),
        (lambda m, x: m.h(m.l(x, m.s.expand(1, 2, 8).contiguous())[0].mean(1)), "seq", [6, 8],
         {"l": lambda: torch.nn.GRU(8, 8, batch_first=True), "s": lambda: _par(1, 1, 8), **_HEAD}, "initial state"),
        (lambda m, x: m.h(m.l(x, m.s)[0].mean(1)), "seq", [6, 8],
         {"l": lambda: torch.nn.GRU(8, 8, batch_first=True), "s": lambda: _par(1, 2, 8), **_HEAD}, "initial state"),
        (lambda m, x: m.h(m.u(x, (12, 12)).mean((2, 3))), "map", [3, 6, 6],
         {"u": lambda: torch.nn.ConvTranspose2d(3, 4, 3, 2, 1), "h": lambda: _lin(4, 3)}, "called with 2"),
        (lambda m, x: m.h(x + torch.add(m.p, m.p, alpha=2)), "vec", [8], {"p": lambda: _par(1, 8), **_HEAD}, "alpha"),
        (lambda m, x: m.h(x + torch.div(m.p, 2, rounding_mode="floor")), "vec", [8],
         {"p": lambda: _par(1, 8), **_HEAD}, "rounding_mode"),
        (lambda m, x: m.h(x + m.p.to(torch.float64).float()), "vec", [8], {"p": lambda: _par(1, 8), **_HEAD}, "float64"),
        (lambda m, x: m.h(x + m.p.clamp(min=m.p.mean(1, keepdim=True))), "vec", [8],
         {"p": lambda: _par(1, 8), **_HEAD}, "tensor as an option"),
        (lambda m, x: m.h(_F.layer_norm(x, (8,), None, m.p)), "vec", [8], {"p": lambda: _par(8), **_HEAD}, "no weight"),
        (lambda m, x: m.h(_F.group_norm(x, 2, m.p)), "vec", [8], {"p": lambda: _par(8), **_HEAD}, "only one of"),
        (lambda m, x: m.h(_F.batch_norm(x, m.r, m.v, m.p)), "vec", [8],
         {"p": lambda: _par(8), "r": lambda: torch.nn.Buffer(torch.zeros(8)),
          "v": lambda: torch.nn.Buffer(torch.ones(8)), **_HEAD}, "only one of"),
    ],
)  # fmt: skip
def test_bug_200_paper_import_names_the_option_it_cannot_write(fn, kind, dims, parts, named):
    """Was: the option was dropped; a card that computes something else was written."""
    from dlnet.paper_import import ImportUnsupported

    with pytest.raises(ImportUnsupported, match=named):
        _rebuild(fn, kind, dims, **{k: v() for k, v in parts.items()})


def test_bug_200_functional_batch_norm_keeps_its_momentum():
    """Was: F.batch_norm(momentum=0.01) was written as a layer with momentum 0.1."""
    from dlnet.paper_import import nodes_of

    def fn(m, x):
        return _F.batch_norm(x, m.r, m.v, momentum=m.mom)

    for mom in (0.1, 0.01):
        m = _Fwd(fn, r=torch.nn.Buffer(torch.zeros(8)), v=torch.nn.Buffer(torch.ones(8)), mom=mom)
        node = next(
            n for n in nodes_of(m.eval(), None, torch.randn(2, 8))[0] if n["module"] == "batch_norm"
        )
        assert node["args"].get("momentum", 0.1) == mom


def test_bug_201_paper_import_refuses_paired_list_indexing():
    """Was: x[:, idx1, idx2] picks pairs (B, n) in torch; the card picked every combination
    (B, n, n), and a head behind it even had the right output shape."""
    from dlnet.paper_import import ImportUnsupported

    for fn, dims in (
        (lambda m, x: m.h(x[:, [0, 1, 2, 3], [3, 2, 1, 0]]), [8, 8]),
        (lambda m, x: m.h(x[:, [True, False, True, False], :].sum(1)), [4, 4]),  # a mask
        (lambda m, x: m.h(x[:, 0, :] + m.p[:, [0, 2, 1, 3]]), [8, 4]),
    ):
        with pytest.raises(ImportUnsupported, match="index"):
            _rebuild(fn, "seq", dims, h=_lin(4, 3), p=_par(1, 4))
    # one list, also next to a number or a slice, is one axis
    for fn in (
        lambda m, x: m.h(x[:, [0, 2, 4, 6], :].mean(1)[:, :4]),
        lambda m, x: m.h(x[:, 1, [3, 1, 0, 2]]),
        lambda m, x: m.h(x[:, 1:5, [3, 1, 0, 2]].mean(1)),
    ):
        assert _rebuild(fn, "seq", [8, 8], h=_lin(4, 3))["level"] == "B"
    res = _rebuild(
        lambda m, x: m.h(x[:, 0] + m.p[:, 1:, None].squeeze(2)),
        "seq",
        [8, 4],
        h=_lin(4, 3),
        p=_par(1, 5),
    )
    assert res["level"] == "B"


def test_bug_202_nfindr_does_not_depend_on_the_unit_of_the_cube():
    """Was: hsi.nfindr accepted a larger simplex only when its volume grew by 1e-12, an absolute
    number: with small reflectances or many endmembers it returned its random start."""
    from dlnet.toolbox import hsi

    def pure_found(scales, p, seed):
        rng = np.random.default_rng(seed)
        weights = rng.dirichlet(np.ones(p), size=(12, 12))
        weights[0, :p] = np.eye(p)
        cube = weights @ (np.eye(p, p + 2) * scales[:, None])
        em, coords = hsi.nfindr(cube, n_endmembers=p, seed=seed)
        assert np.array_equal(em, cube[coords[:, 0], coords[:, 1]])
        return coords.tolist(), int(sum(r == 0 and c < p for r, c in coords))

    for p in (6, 12):
        ref = pure_found(np.ones(p), p, 0)
        assert ref[1] == p
        for unit in (1e-5, 1e-3, 1e4):
            assert pure_found(np.full(p, unit), p, 0) == ref
    # strong and weak materials together: every axis has its own scale
    assert pure_found(np.logspace(0, -4, 8), 8, 0)[1] == 8


def test_bug_202_nfindr_starts_again_when_the_random_pixels_span_no_volume():
    """Was: with a repeated background spectrum every cofactor of the start was 0 and hsi.nfindr
    returned 0 of 4 pure pixels."""
    from dlnet.toolbox import hsi

    cube = np.zeros((10, 10, 8))
    cube[0, :4] = np.eye(4, 8)
    for seed in range(5):
        _, coords = hsi.nfindr(cube, n_endmembers=4, seed=seed)
        assert sorted(coords.tolist()) == [[0, 0], [0, 1], [0, 2], [0, 3]]
    # a scene with fewer materials than asked for has no simplex: p different pixels, as before
    _, coords = hsi.nfindr(np.ones((5, 5, 8)), n_endmembers=4, seed=0)
    assert len({tuple(c) for c in coords.tolist()}) == 4


def test_bug_203_paper_build_static_node_and_sidecar_standalone(tmp_path):
    """Was: dlnet paper build crashed with standalone.Unsupported on static nodes and did not copy .constants.npz."""
    import shutil
    import subprocess

    from torch import nn

    from dlnet import paper
    from dlnet.paper_import import card_of, to_yaml

    class StaticSidecarNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.const = torch.randn(1, 64, 65)  # 4160 > SIDECAR_MIN -> .constants.npz
            self.bias_mlp = nn.Sequential(nn.Linear(65, 65), nn.ReLU())
            self.p = nn.Parameter(torch.randn(1, 1, 65))
            self.fc = nn.Linear(65, 3)

        def forward(self, x):
            return self.fc((x + self.const + self.bias_mlp(self.p)).mean(dim=1))

    torch.manual_seed(0)
    orig = StaticSidecarNet().eval()
    c = card_of(orig, "seq", [64, 65], classes=3, name="StaticSidecar")
    card_path = tmp_path / "src" / "side.yaml"
    card_path.parent.mkdir()
    card_path.write_text(to_yaml(c, out_path=card_path), encoding="utf-8")
    loaded = paper.load(card_path)
    pkg = paper.build(loaded, out=tmp_path / "out", log=lambda *_: None)

    # Move the package: card.yaml still finds its constants, model.py runs without dlnet and
    # computes what the original computes
    moved = tmp_path / "moved_pkg"
    shutil.move(str(pkg), str(moved))
    shutil.rmtree(tmp_path / "src")
    again = paper.load(moved / "card.yaml")
    arch = paper.to_arch(again)
    from dlnet import zoo
    from dlnet.paper_import import copy_weights

    mine = zoo.build_model(arch).eval()
    left = copy_weights(orig, mine, again)
    assert left == {"unmatched_official": [], "unmatched_card": []}
    x = torch.randn(5, 64, 65)
    with torch.no_grad():
        torch.save({"sd": mine.state_dict(), "x": x, "y": orig(x)}, moved / "io.pt")
    code = (
        "import sys, torch; sys.path.insert(0, sys.argv[1]); "
        "sys.meta_path.insert(0, type('B', (), {'find_spec': staticmethod("
        "lambda n, *a: (_ for _ in ()).throw(ImportError('blocked ' + n)) "
        "if n == 'dlnet' or n.startswith('dlnet.') else None)})()); "
        "import model; m = model.build_model().eval(); d = torch.load(sys.argv[1] + '/io.pt'); "
        "mine = m.state_dict(); assert [v.shape for v in mine.values()] == [v.shape for v in d['sd'].values()]; "
        "m.load_state_dict(dict(zip(mine, d['sd'].values()))); "
        "assert float((m(d['x']) - d['y']).abs().max()) < 1e-5; print('same')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, str(moved)], check=False, capture_output=True, text=True
    )
    assert r.returncode == 0 and "same" in r.stdout, r.stderr


def test_bug_203_static_activations_are_the_ones_of_the_activation_op():
    """Was: `static` read its activations from ops_prim inside a function, which no standalone
    package can hold. Its own table must stay equal to the one of the `activation` op."""
    from dlnet.zoo.ops_prim import ACT
    from dlnet.zoo.ops_static import _activation_table

    mine = _activation_table()
    assert set(mine) == set(ACT)
    for fn, build in ACT.items():
        for a, b in ((None, None), (1, 2)):
            if a is None and fn in ("softmax", "log_softmax", "threshold"):
                continue  # these have no default
            assert repr(mine[fn](a, b)) == repr(build(a, b))


def test_bug_203_paper_check_accepts_a_window_partition(tmp_path):
    """Was: between a window partition and its reverse the batch axis is merged with another one;
    `paper check` and `paper build` refused such a card although the network is valid."""
    from dlnet import paper
    from dlnet.paper_import import card_of, to_yaml

    def windows(m, x):
        b, n, c = x.shape
        y = x.reshape(b * 2, n // 2, c)
        y = m.a(y) + y.mean(1, keepdim=True)
        return m.h(y.reshape(b, n, c).mean(1))

    path = tmp_path / "w.yaml"
    net = _Fwd(windows, a=_lin(4, 4), h=_lin(4, 3))
    path.write_text(to_yaml(card_of(net.eval(), "seq", [6, 4], 3, "W")), encoding="utf-8")
    card = paper.load(path)
    res = paper.check(card)
    assert res["ok"] and res["params"] == sum(p.numel() for p in net.parameters())
    assert [n["shape"] for n in res["nodes"][:3]] == [[3, 4], [3, 4], [1, 4]]
    pkg = paper.build(card, out=tmp_path / "out", log=lambda *_: None)
    assert "3 x 4" in (pkg / "architecture.svg").read_text(encoding="utf-8")
    card["architecture"] = card["architecture"][:2]  # it ends inside the windows
    assert "still merged" in paper.check(card)["issues"][0]


def test_bug_204_diagram_renders_graph_primitives():
    """Was: diagram.svg crashed on graph specs containing share, param, static, or merge ops other than concat/add/mul."""
    import xml.etree.ElementTree as ET

    from torch import nn

    from dlnet import diagram, paper
    from dlnet.paper_import import card_of

    class GraphPrimNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.randn(1, 8))
            self.const = torch.ones(1, 8)
            self.fc = nn.Linear(8, 8)
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            h = self.fc(x + self.p + self.const)
            h = self.fc(h) - x
            return self.head(h)

    c = card_of(GraphPrimNet().eval(), "vec", [8], classes=4, name="GraphPrim")
    arch = paper.to_arch(c, 4)
    svg = diagram.svg(arch, title="GraphPrim")
    ET.fromstring(svg)
    for text_ in ("Learned tensor", "Constant", "subtract", "same weights as"):
        assert text_ in svg


def test_bug_204_diagram_draws_every_merge():
    """Was: diagram.svg knew concat, add and mul only."""
    import xml.etree.ElementTree as ET

    from dlnet import diagram, zoo
    from dlnet.zoo.ops_prim import MERGES

    three = {"attention", "where", "mha"}
    args = {"einsum": {"equation": "bij,bij->bij"}, "compare": {"fn": "gt"}, "mha": {"heads": 2},
            "matmul": {}, "concat": {"axis": 1}, "stack": {"axis": 1}}  # fmt: skip
    special = {"complex", "linear_fn", "conv_fn"}
    for how in sorted(set(MERGES) - special):
        nodes = [{"id": "a", "op": "scalar", "fn": "mul", "value": 2.0},
                 {"id": "m", "op": how, "from": ["a", "input", "a"][: 3 if how in three else 2], **args.get(how, {})}]  # fmt: skip
        arch = {"spec": {"op": "graph", "nodes": nodes}, "input": {"kind": "seq", "dims": [4, 4]},
                "head": "none", "out_dim": 2}  # fmt: skip
        zoo.check(arch["spec"], "seq", (4, 4))
        ET.fromstring(diagram.svg(arch))
    fixed = {"id": "w", "op": "param", "shape": [4, 4], "learned": False}
    arch["spec"]["nodes"] = [fixed, {"id": "m", "op": "linear_fn", "from": ["input", "w"]}]
    svg = diagram.svg(arch)
    assert "Linear (computed weights)" in svg and "Constant" in svg


def test_bug_205_paper_import_preserves_shared_weights():
    """Was: paper_import duplicated weights for shared F.linear, shared nn.MultiheadAttention, and a Linear reused as the head."""
    import torch.nn.functional as F
    from torch import nn

    from dlnet.paper_import import rebuild_check

    class SharedFuncLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8) * 0.1)
            self.b = nn.Parameter(torch.zeros(8))
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            x = F.relu(F.linear(x, self.w, self.b))
            x = F.relu(F.linear(x, self.w, self.b))
            return self.head(x)

    class SharedMHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            x = x + self.attn(x, x, x)[0]
            x = x + self.attn(x, x, x)[0]
            return self.head(x.mean(dim=1))

    class SharedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            return self.fc(F.relu(self.fc(x)))

    torch.manual_seed(0)
    for mod, kind, dims, cls in [
        (SharedFuncLinear(), "vec", [8], 4),
        (SharedMHA(), "seq", [4, 8], 4),
        (SharedHead(), "vec", [8], 8),
    ]:
        res = rebuild_check(mod.eval(), kind, dims, classes=cls)
        assert res["level"] == "B" and res["params_card"] == res["params_official"], (
            f"{type(mod).__name__}: {res}"
        )


@pytest.mark.parametrize(
    "fn, parts",
    [  # one weight in two different calls: an input of both, not two layers with a copy each
        (lambda m, x: m.h(_F.linear(_F.linear(x, m.w), m.w.transpose(0, 1))), {"w": lambda: _par(6, 8), **_HEAD}),
        (lambda m, x: m.h((_F.conv1d(x[:, None], m.w, stride=1)[..., :3] + _F.conv1d(x[:, None], m.w, stride=2)).flatten(1)),
         {"w": lambda: _par(1, 1, 3), "h": lambda: _lin(3, 3)}),
        (lambda m, x: m.h(_F.layer_norm(_F.layer_norm(x, (8,), m.w, m.b) + 1, (8,), m.w, m.b)),
         {"w": lambda: _par(8), "b": lambda: _par(8), **_HEAD}),
    ],
)  # fmt: skip
def test_bug_205_paper_import_ties_functional_weights(fn, parts):
    """Was: every F.linear / F.conv / F.layer_norm call got its own copy of the weights."""
    res = _rebuild(fn, "vec", [8], **{k: v() for k, v in parts.items()})
    assert res["level"] == "B" and res["params_card"] == res["params_official"], res


def test_bug_205_draft_of_a_model_whose_head_is_an_earlier_layer(tmp_path):
    """Was: the reused layer was written as a classifier with weights of its own."""
    import yaml

    from dlnet.paper_import import draft

    (tmp_path / "m.py").write_text(
        "import torch\nfrom torch import nn\nclass Net(nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n        self.fc = nn.Linear(8, 8)\n"
        "    def forward(self, x):\n        return self.fc(torch.relu(self.fc(x)))\n",
        encoding="utf-8",
    )
    off = {"repo": "https://example.com/r#1: x", "commit": "a" * 40, "entry": "m.py:Net"}
    card = yaml.safe_load(draft(off, tmp_path, "vec", [8], "Tied", classes=8))
    assert card["head"] == "none" and card["architecture"][-1]["share"] == "fc"
    assert card["official"] == off


def test_bug_206_paper_import_optional_none_forward_arg():
    """Was: paper_import crashed on forward(self, x, mask=None) because plain _Tracer traced without concrete_args."""
    import torch.nn.functional as F
    from torch import nn

    from dlnet.paper_import import rebuild_check

    class OptionalMaskNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x, mask=None):
            h = F.relu(self.fc1(x))
            if mask is not None:
                h = h * mask
            return self.fc2(h)

    res = rebuild_check(OptionalMaskNet().eval(), "vec", [8], classes=4)
    assert res["level"] == "B"

    class Defaults(OptionalMaskNet):  # keyword only, a number, and control flow on the shape
        def forward(self, x, mask=None, scale=0.5, *, extra=None):
            if x.shape[1] % 2 == 0:
                x = x * scale
            return super().forward(x if extra is None else x + extra)

    res = rebuild_check(Defaults().eval(), "vec", [8], classes=4)
    assert res["level"] == "B"


def test_bug_207_official_stubs_from_import_runtime_error_and_draft_method(tmp_path, monkeypatch):
    """Was: OFFICIAL_MODEL_PY stubs failed `from stub import X`, stubs returned None silently if called at runtime, and draft() dropped official.method."""
    import importlib.util

    from dlnet import paper
    from dlnet.paper_import import draft

    off_dir = tmp_path / "off"
    off_dir.mkdir()
    (off_dir / "m.py").write_text(
        "import torch.nn as nn\n"
        "from fake_opt_pkg import UnusedSymbol\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n"
        "    def predict(self, x):\n"
        "        return self.fc(x)\n"
        "class BadNet(Net):\n"
        "    def forward(self, x):\n"
        "        return UnusedSymbol(x)\n",
        encoding="utf-8",
    )
    card_path = tmp_path / "c.yaml"
    card_path.write_text(
        "paper:\n  name: StubFromImport\n"
        f"official:\n  repo: https://example.com/r\n  commit: {'a' * 40}\n"
        "  entry: m.py:Net\n  stub_modules: [fake_opt_pkg]\n  method: predict\n"
        "input: {kind: vec, dims: [4]}\n",
        encoding="utf-8",
    )
    card = paper.load(card_path)
    pkg = paper.build(card, out=tmp_path / "out", log=lambda *_: None)

    monkeypatch.delitem(sys.modules, "fake_opt_pkg", raising=False)
    monkeypatch.setenv("DLNET_OFFICIAL_ROOT", str(off_dir))
    spec = importlib.util.spec_from_file_location("test_bug_207_official_model", pkg / "model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.build_model()
    assert net(torch.randn(2, 4)).shape == (2, 2)
    # Using a stubbed name must raise an error naming it, however it is used
    stub = sys.modules["fake_opt_pkg"]
    for use in (lambda: stub.UnusedSymbol(), lambda: stub.ops.UnusedSymbol(1),
                lambda: isinstance(1, stub.UnusedSymbol)):  # fmt: skip
        with pytest.raises(RuntimeError, match="fake_opt_pkg.*UnusedSymbol"):
            use()
    with pytest.raises(TypeError, match="fake_opt_pkg.UnusedSymbol"):
        torch.ones(1) * stub.UnusedSymbol

    # Same runtime error in paper.official_model
    monkeypatch.delitem(sys.modules, "fake_opt_pkg", raising=False)
    bad_card = {**card, "official": {**card["official"], "entry": "m.py:BadNet", "method": None}}
    _, run_bad = paper.official_model(bad_card, off_dir)
    with pytest.raises(RuntimeError, match="fake_opt_pkg.*UnusedSymbol"):
        run_bad(torch.randn(2, 4))

    drafted = draft(card["official"], off_dir, "vec", [4], "StubFromImport", classes=2)
    assert "method: predict" in drafted


def test_bug_207_stubs_may_be_used_while_the_file_is_imported(tmp_path, monkeypatch):
    """The nearest use that must still work: a registry decorator and a logger of a package that
    is not installed (they replaced the class by None before)."""
    from dlnet import paper

    (tmp_path / "m.py").write_text(
        "from torch import nn\n"
        "from fake_reg_pkg import register, get_logger, cfg\n"
        "log = get_logger('x', level=1)\n"
        "@register\nclass Net(nn.Linear):\n"
        "    def __init__(self):\n        super().__init__(4, 2)\n"
        "@register(name='big', size=2)\nclass Big(Net):\n    pass\n"
        "class Bad(Net):\n    def forward(self, x):\n        return super().forward(x) + cfg()\n",
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "fake_reg_pkg", raising=False)
    off = {"repo": "r", "commit": "c", "stub_modules": ["fake_reg_pkg"]}
    for cls in ("Net", "Big", "Bad"):  # the second time the stub is in sys.modules already
        card = {"paper": {"name": "Reg"}, "official": {**off, "entry": f"m.py:{cls}"}}
        _, run = paper.official_model(card, tmp_path)
        if cls == "Bad":
            with pytest.raises(RuntimeError, match=r"fake_reg_pkg\.cfg"):
                run(torch.ones(1, 4))
        else:
            assert run(torch.ones(1, 4)).shape == (1, 2)


def test_bug_208_vendor_add_core_ops_paper(tmp_path):
    """Was: dlnet vendor add failed on nn.conv, nn.maxpool, and nn.avgpool due to function-local relative imports in dlnet/zoo/ops_paper.py."""
    from dlnet import vendor

    res = vendor.add(tmp_path, ["nn.conv", "nn.maxpool", "nn.avgpool"])
    assert set(res["targets"]) == {"nn.conv", "nn.maxpool", "nn.avgpool"}
    assert not [p for p in vendor.check(tmp_path) if p.severity == "error"]


def test_bug_209_hsi_pca_pansharpen_and_slic_when_pixels_lt_components():
    """Was: hsi.pca (and pansharpen_pca / slic) crashed with reshape ValueError when H * W < n_components."""
    from dlnet.toolbox import hsi

    rng = np.random.default_rng(0)
    patch = rng.normal(size=(2, 2, 10))
    scores, comps, evr = hsi.pca(patch)
    assert scores.shape == (2, 2, 10) and comps.shape == (10, 10) and evr.shape == (10,)
    assert abs(float(evr.sum()) - 1.0) < 1e-12
    # Lossless reconstruction
    recon = scores.reshape(-1, 10) @ comps + patch.reshape(-1, 10).mean(axis=0)
    assert np.allclose(recon.reshape(2, 2, 10), patch, atol=1e-12)
    fused = hsi.pansharpen_pca(np.abs(patch) + 0.1, rng.uniform(0.1, 1.0, size=(2, 2)))
    assert fused.shape == (2, 2, 10)
    segs = hsi.slic(rng.normal(size=(2, 1, 5)), n_segments=1)
    assert segs.shape == (2, 1)


def test_bug_210_paper_import_static_shape_size_and_batch2_const():
    """Was: paper_import crashed with KeyError on `self.p / x.shape[1]` and misclassified constant tensors with leading dim 2 as batch-sized."""
    from torch import nn

    from dlnet.paper_import import rebuild_check

    class ParamDivSize(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.rand(1, 8) + 0.5)
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            return self.head(x + self.p / x.shape[1])

    class ConstDim0Is2(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            w = torch.ones(2, 8, device=x.device)
            pos = torch.arange(2, device=x.device, dtype=x.dtype).unsqueeze(1)
            return self.head((x * w.unsqueeze(0) + pos.unsqueeze(0)).sum(dim=1))

    assert rebuild_check(ParamDivSize().eval(), "vec", [8], classes=3)["level"] == "B"
    assert rebuild_check(ConstDim0Is2().eval(), "seq", [2, 8], classes=3)["level"] == "B"


@pytest.mark.parametrize(
    "fn, dims",
    [
        (lambda m, x: m.h(x + (m.p.permute(1, 0).reshape(1, -1) * x.shape[2])[None]), [4, 8]),
        (lambda m, x: m.h(x + m.p.swapaxes(axis0=0, axis1=1)[None, :, : x.shape[2]]), [1, 8]),
        (lambda m, x: m.h(x + torch.permute(m.p, dims=(1, 0))[None]), [1, 8]),
        # B is read from the input: filled for each batch, whatever the batch of the import run
        (lambda m, x: m.h(torch.cat([torch.ones((x.shape[0], 1, 8)), x + m.p[0]], 1)), [4, 8]),
        (
            lambda m, x: m.h(
                torch.cat([m.p.transpose(0, 1)[None].expand(x.shape[0], -1, -1), x], 1)
            ),
            [4, 8],
        ),
    ],
)
def test_bug_210_sizes_and_batch_axes_in_computed_weights(fn, dims):
    """Was: see above; tensors as large as the batch must stay so."""
    res = _rebuild(lambda m, x: fn(m, x).mean(1), "seq", dims, h=_lin(8, 3), p=_par(8, 1))
    assert res["level"] == "B", res


def test_bug_210_a_model_that_only_takes_one_batch_size_is_still_imported():
    """The run with one more sample is a help, not a condition."""
    from dlnet.paper_import import nodes_of

    net = _Fwd(lambda m, x: m.h(x.view(2, 8) + torch.zeros(2, 8)), h=_lin(8, 3))
    assert nodes_of(net.eval(), 3, torch.randn(2, 8))[1]


def test_bug_211_latex_label_sanitized_and_none_nan(tmp_path):
    """Was: latex.write un-escaped %/#/$ in \\label{}, crashed on ref val=None, and dropped \\textbf on NaN test."""
    from dlnet import latex

    run = tmp_path / "run_50%_#1~a^b"
    run.mkdir()
    board = {
        "metric": "accuracy",
        "top_k": [
            {
                "name": "top1_div",
                "params": 1000,
                "val_mean": 0.9,
                "val_std": 0.0,
                "test": {"score": float("nan")},
                "test_std": 0.0,
                "n_runs": 1,
            },
            {
                "name": "top2_ok",
                "params": 1000,
                "val_mean": 0.85,
                "val_std": 0.0,
                "test": {"score": 0.85},
                "test_std": 0.0,
                "n_runs": 1,
            },
        ],
        "reference": [
            {"name": "SVM", "val": 0.80, "test": {"score": 0.79}},
            {"name": "RF", "val": None, "test": {"score": 0.75}},
        ],
    }
    (run / "leaderboard.json").write_text(json.dumps(board), encoding="utf-8")
    tex = latex.write(run).read_text(encoding="utf-8")
    lbl_line = next(ln for ln in tex.splitlines() if r"\label{" in ln)
    assert not any(ch in lbl_line for ch in ("%#", "$", "&", "~", "^", "%", "#"))
    assert r"\textbf{0.8500}" in tex
    assert r"\label{tab:run_50-_-1-a-b}" in tex and "SVM" in tex and "RF" not in tex
    board["reference"] = board["reference"][1:]  # only the failed one: still a row
    assert "RF & classical & -- & --" in latex.table(board)
    for name, label in (("indian_pines", "indian_pines"), ("%%", "run")):  # the usual name is kept
        run = tmp_path / name
        run.mkdir()
        (run / "leaderboard.json").write_text(json.dumps({"top_k": []}), encoding="utf-8")
        assert rf"\label{{tab:{label}}}" in latex.write(run).read_text(encoding="utf-8")


def test_bug_212_plot_diagnostics_ndarray_float32_and_ref_none(tmp_path):
    """Was: toolbox.plot diagnostics crashed on NumPy ndarray / float32 inputs, and render_from_run crashed on ref val=None."""
    import xml.etree.ElementTree as ET

    from dlnet.toolbox import plot

    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_prob = np.array([0.1, 0.9, 0.6, 0.8, 0.4, 0.2], dtype=np.float32)

    ET.fromstring(plot.confusion_matrix(y_true, y_pred).svg)
    ET.fromstring(plot.roc_curve(y_true, y_prob).svg)
    ET.fromstring(plot.pr_curve(y_true, y_prob).svg)
    ET.fromstring(plot.calibration_curve(y_true, y_prob).svg)
    same = plot.roc_curve(y_true.tolist(), y_prob.astype(float).tolist())  # lists: as before
    assert plot.roc_curve(y_true, y_prob).data() == same.data()
    assert (
        plot.confusion_matrix(y_true, y_pred).data()
        == plot.confusion_matrix(y_true.tolist(), y_pred.tolist()).data()
    )
    big = np.array([255, 3], dtype=np.uint8)  # 255 + 1 does not fit in uint8
    assert plot.confusion_matrix(big, big).data()
    scores = np.array([0.8, 0.9], dtype=np.float32)  # the plots over seeds and epochs too
    ET.fromstring(plot.seed_variance({"mlp": scores}).svg)
    ET.fromstring(plot.learning_curves({"mlp": np.array([[1, 0.5], [2, 0.7]])}).svg)
    ET.fromstring(plot.budget_vs_score({"mlp": np.array([[1, 0.5], [2, 0.7]])}).svg)
    for bad in (np.array([]), []):
        with pytest.raises(ValueError, match="non-zero length"):
            plot.confusion_matrix(bad, bad)

    (tmp_path / "leaderboard.json").write_text(
        json.dumps(
            {
                "metric": "accuracy",
                "top_k": [
                    {
                        "name": "top1_mlp",
                        "params": 1000,
                        "val_mean": 0.9,
                        "val_std": 0.01,
                        "runs": {"val": [0.9, 0.91]},
                    }
                ],
                "reference": [{"name": "SVM", "val": 0.85}, {"name": "RF", "val": None}],
            }
        ),
        encoding="utf-8",
    )
    ET.fromstring(plot.render_from_run("paired_difference", tmp_path).svg)


def test_bug_213_hsi_resample_one_band_and_far_targets():
    """Was: hsi.resample_bands returned NaN for a cube of one band and for a Gaussian target far
    from every source band (0 / 0)."""
    from dlnet.toolbox import hsi

    one = np.arange(4.0).reshape(2, 2, 1)
    assert np.array_equal(
        hsi.resample_bands(one, [500.0], [400.0, 500.0]), np.repeat(one, 2, axis=2)
    )
    assert np.allclose(hsi.resample_bands(one, [500.0], [510.0], method="gaussian", fwhm=10.0), one)
    with pytest.raises(ValueError, match="fwhm must be provided"):  # no spacing to derive it from
        hsi.resample_bands(one, [500.0], [500.0], method="gaussian")
    cube = np.random.default_rng(0).uniform(size=(2, 2, 3))
    far = hsi.resample_bands(cube, [400.0, 500.0, 600.0], [2000.0], method="gaussian", fwhm=10.0)
    assert np.allclose(far[..., 0], cube[..., 2])  # the nearest band
    near = hsi.resample_bands(cube, [400.0, 500.0, 600.0], [450.0], method="gaussian")
    sigma = 100.0 / (2 * np.sqrt(2 * np.log(2)))
    w = np.exp(-0.5 * ((np.array([400.0, 500.0, 600.0]) - 450.0) / sigma) ** 2)
    assert np.allclose(near[..., 0], cube @ w / w.sum())  # the usual case is unchanged


def test_bug_213_hsi_one_nan_pixel_does_not_blank_a_band():
    """Was: one NaN pixel made hsi.colorize black and gave a band score 0 (mutual information) or
    NaN (variance) in hsi.band_selection."""
    from dlnet.toolbox import hsi

    rng = np.random.default_rng(0)
    cube = rng.uniform(0.1, 1.0, size=(10, 10, 4))
    labels = (cube[:, :, 0] > 0.5).astype(int)
    clean = cube.copy()
    cube[0, 0, :] = np.nan
    for stretch in (None, (2.0, 98.0)):
        rgb = hsi.colorize(cube, stretch=stretch)
        ref = hsi.colorize(clean, stretch=stretch)
        assert np.all(rgb[0, 0] == 0.0) and np.abs(rgb - ref).reshape(-1, 3)[1:].max() < 0.05
    for method in ("mutual_info", "variance"):
        chosen, scores = hsi.band_selection(cube, 2, method=method, labels=labels)
        ref_chosen, ref_scores = hsi.band_selection(clean, 2, method=method, labels=labels)
        assert np.array_equal(chosen, ref_chosen) and np.allclose(scores, ref_scores, atol=0.03)
        cube_dead = cube.copy()
        cube_dead[..., 3] = np.nan  # a band without any data scores 0 and stays black
        assert hsi.band_selection(cube_dead, 2, method=method, labels=labels)[1][3] == 0.0
    assert hsi.colorize(cube_dead, bands=(0, 1, 3))[..., 2].max() == 0.0


def test_bug_214_hsi_mnf_2x1_and_spectral_index_wl_validation():
    """Was: hsi.mnf crashed with NaN covariance on 2x1 cubes; hsi.spectral_index crashed with IndexError on mismatched wavelengths length."""
    from dlnet.toolbox import hsi

    rng = np.random.default_rng(0)
    t, _, _ = hsi.mnf(rng.normal(size=(2, 1, 4)))
    assert t.shape == (2, 1, 4) and np.all(np.isfinite(t))

    with pytest.raises(ValueError, match="wavelengths"):
        hsi.spectral_index(np.ones((2, 2, 3)), "ndvi", wavelengths=[400, 500, 600, 700, 850])


def test_bug_215_paper_import_swapaxes_kwargs_and_0d_param_stack():
    """Was: paper_import crashed with TypeError on torch.swapaxes(axis0=..., axis1=...) and RuntimeError on 0-D Parameters in torch.stack."""
    from torch import nn

    from dlnet.paper_import import rebuild_check

    class SwapKwargs(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(6, 3)

        def forward(self, x):
            return self.head(torch.swapaxes(x, axis0=1, axis1=2).mean(dim=1))

    class Stack0DParam(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(0.5))
            self.b = nn.Parameter(torch.tensor(-0.3))
            self.head = nn.Linear(2, 3)

        def forward(self, x):
            return self.head(x * torch.stack([self.a, self.b]))

    assert rebuild_check(SwapKwargs().eval(), "seq", [6, 8], classes=3)["level"] == "B"
    assert rebuild_check(Stack0DParam().eval(), "vec", [2], classes=3)["level"] == "B"
    zero_d = _Fwd(
        lambda m, x: m.h(x * m.g.exp() + m.g), g=torch.nn.Parameter(torch.tensor(0.3)), h=_lin(2, 3)
    )
    assert rebuild_check(zero_d.eval(), "vec", [2], classes=3)["level"] == "B"


def test_bug_216_vendor_check_ignores_function_local_names(tmp_path):
    """Was: vendor.check._bound_names walked function bodies, missing broken relative imports of function-local variables."""
    from dlnet import vendor

    vendor.add(tmp_path, ["hsi.pca"])
    (tmp_path / "lib" / "hsi" / "broken_import.py").write_text(
        "from .transform import flat\n", encoding="utf-8"
    )
    probs = [p for p in vendor.check(tmp_path) if p.code == "VENDOR_BROKEN_IMPORT"]
    assert [p.message.split()[0] for p in probs] == ["flat"]
    # names a module does define, in every place that binds one, are not reported
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "os", "K", "fn"]
    (tmp_path / "lib" / "hsi" / "names.py").write_text(
        "import os.path\nif True:\n    a = 1\nelse:\n    b = 2\ntry:\n    c = 1\nexcept ValueError:\n    d = 2\n"
        "for e in range(2):\n    pass\nwith open(os.devnull) as f:\n    pass\nclass K:\n    hidden = 1\n"
        "h = [q for q in range(3)]\n"
        "def fn():\n    global g\n    g = local = 1\nfn()\n",
        encoding="utf-8",
    )
    (tmp_path / "lib" / "hsi" / "broken_import.py").write_text(
        f"from .names import {', '.join(names)}, hidden, local, q\n", encoding="utf-8"
    )
    probs = [p for p in vendor.check(tmp_path) if p.code == "VENDOR_BROKEN_IMPORT"]
    assert sorted(p.message.split()[0] for p in probs) == ["hidden", "local", "q"]


def test_bug_217_isodata_merge_weights_belong_to_the_merged_clusters():
    """Was: after a split hsi.isodata merged with the cluster sizes from before the split (other
    indices), so the merged centroid was not the mean of its pixels."""
    from dlnet.toolbox import hsi

    pts = np.zeros((100, 2))
    pts[:40, 0] = np.linspace(-0.8, 0.8, 40)
    pts[40:42] = [20.0, 0.0]
    pts[42:] = [20.0, 9.0]
    pts[0], pts[85] = pts[85].copy(), pts[0].copy()
    cube = pts.reshape(10, 10, 2)
    kw = {"n_clusters": 3, "min_samples": 2, "split_std": 0.3, "merge_dist": 6.0, "seed": 0}
    # iteration 1 splits the wide cluster; its halves are merged only after a new assignment
    _, cen = hsi.isodata(cube, max_iter=1, **kw)
    std = np.linspace(-0.8, 0.8, 40).std()
    assert np.allclose(sorted(c[0] for c in cen if c[0] < 5), [-std, std])
    _, cen = hsi.isodata(cube, max_iter=2, **kw)
    assert sorted(np.round(cen, 9).tolist()) == [[0.0, 0.0], [20.0, 0.0], [20.0, 9.0]]


def test_bug_217_isodata_merged_centroid_is_the_mean_of_its_pixels():
    """Was: see above; without a split the merge was right and must stay so."""
    from dlnet.toolbox import hsi

    rng = np.random.default_rng(1)
    pts = np.concatenate([rng.normal([0, 0], 0.1, (30, 2)), rng.normal([2, 0], 0.1, (10, 2)),
                          rng.normal([50, 0], 0.1, (24, 2))])  # fmt: skip
    labels, cen = hsi.isodata(pts.reshape(8, 8, 2), n_clusters=3, merge_dist=5.0, seed=0)
    assert len(cen) == 2 and np.bincount(labels.ravel()).tolist() in ([24, 40], [40, 24])
    assert np.allclose(sorted(cen[:, 0]), [pts[:40, 0].mean(), pts[40:, 0].mean()])


# ---------------------------------------------------------------- BUG-136..154: data and splits
REFUSED = (CliError, SystemExit)  # a message for the user, not a traceback


def _o2_args(path, *argv):
    return cli.build_parser().parse_args(["design", "--data", str(path), *argv])


def _o2_npz(tmp_path, **arrays):
    path = tmp_path / "data.npz"
    np.savez(path, **arrays)
    return path


def _o2_load(path, *argv, plugin="auto"):
    """(plugin, data) as `dlnet design` loads them."""
    from dlnet.design_run import prepare_data

    p = plugins.route(str(path)) if plugin == "auto" else plugins.get_plugin(plugin)
    return p, prepare_data(p, _o2_args(path, *argv))


def _o2_exported(plugin, data, path, tmp_path, monkeypatch, seed=0):
    """(the data as the exported train.py builds it, the config.yaml it reads)."""
    from dlnet import array_data, hsi_data

    for name, mod in {"core": core, "array_data": array_data, "hsi_data": hsi_data}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    model = type(sys)("model")
    model.build_model = model.count_params = None
    monkeypatch.setitem(sys.modules, "model", model)
    cfg = {"data": plugin.data_config(data), "task": data["task"], "split_seed": seed,
           "arch": {"lr": 1e-3, "wd": 0.0, "batch": 8}, "recipe": {"epochs": 1}}  # fmt: skip
    cfg = json.loads(json.dumps(core._plain(cfg)))
    (tmp_path / "config.yaml").write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(path)])
    scope = {"__file__": str(tmp_path / "train.py")}
    exec(compile(plugin.train_template.split("torch.manual_seed")[0], "train.py", "exec"), scope)  # noqa: S102
    return scope["data"], cfg


def _o2_meta(data):
    """preprocess.json of a package trained on `data`."""
    keys = ("task", "classes", "y_mean", "y_std", "preprocess")
    return json.loads(json.dumps(core._plain({k: data.get(k) for k in keys})))


def _o2_waves(rng, n=1200):
    t = np.arange(n)
    return np.stack([5 * np.sin(t / 4), 5 * np.cos(t / 4)], 1) + rng.normal(size=(n, 2))


def test_bug_136_a_constant_added_to_a_channel_changes_no_forecast(tmp_path, monkeypatch):
    """Was: one mean and std for the targets of all channels, so a pressure near 100000 beside a
    temperature left the targets of the network constant (std 7e-05)."""
    s = _o2_waves(np.random.default_rng(0))
    path = _o2_npz(tmp_path, series=s + [0, 1e5])
    p, d = _o2_load(path, "--lookback", "24", "--horizon", "6")
    near = _o2_load(_o2_npz(tmp_path, series=s), "--lookback", "24", "--horizon", "6")[1]
    assert torch.allclose(d["ytr"], near["ytr"], atol=1e-3)
    assert torch.allclose(d["Xtr"], near["Xtr"], atol=1e-3)
    # row-major (step, channel): undoing the scaling gives the raw windows, in the package as well
    for split in ("tr", "va", "te"):
        raw = near["y" + split].numpy() * near["y_std"] + near["y_mean"]
        assert np.allclose(raw, near["y_raw"][split], atol=1e-4)
    path = _o2_npz(tmp_path, series=s + [0, 1e5])
    again, _ = _o2_exported(p, d, path, tmp_path, monkeypatch)
    assert torch.equal(again["yte"], d["yte"]) and torch.equal(again["Xte"], d["Xte"])
    meta = _o2_meta(d)
    assert np.allclose(d["yte"].numpy() * meta["y_std"] + meta["y_mean"], d["y_raw"]["te"])


def test_bug_136_one_step_of_one_channel_is_scored_row_by_row(tmp_path):
    """Was: with --horizon 1 and one channel the targets were (N, 1) and the predictions (N,): the loss
    and every score compared each forecast with every target (rmse 3.6 where 0.5 is reached)."""
    s = _o2_waves(np.random.default_rng(0))[:, 0]
    p, d = _o2_load(_o2_npz(tmp_path, series=s), "--lookback", "24", "--horizon", "1")
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(24, 1))
    tr = core.Trainer(net, d, lr=1e-2, wd=0.0, batch=32, seed=0)
    tr.fit(20)
    rows = tr.evaluate("va")["rmse"], np.sqrt(np.mean((tr.last_pred - d["y_raw"]["va"]) ** 2))
    ref = {r["name"]: r["va"]["rmse"] for r in p.reference(d)}
    assert tr.last_pred.shape == d["y_raw"]["va"].shape and rows[0] == pytest.approx(rows[1])
    last = d["Xva"][:, 0, -1].numpy() * d["preprocess"]["std"] + d["preprocess"]["mean"]
    want = np.sqrt(np.mean((last - d["y_raw"]["va"].ravel()) ** 2))
    assert ref["persistence"] == pytest.approx(want, rel=1e-4)
    assert rows[0] < 1.5 * ref["ridge"] and ref["ridge"] < ref["persistence"]


def test_bug_137_points_in_map_coordinates_keep_their_shape(tmp_path):
    """Was: points became float32 before they were centred, and their mean was a float32 running sum:
    a 6 m object at UTM (500000, 4600000) had a std of 66 m and 13 distinct values of y."""
    from dlnet import inference

    rng = np.random.default_rng(0)
    pts, y = rng.uniform(-5, 5, (200, 128, 3)), np.arange(200) % 2
    near = _o2_load(_o2_npz(tmp_path, points=pts, y=y))[1]
    path = _o2_npz(tmp_path, points=pts + [500_000, 4_600_000, 100], y=y)
    p, far = _o2_load(path)
    assert np.allclose(far["preprocess"]["std"], near["preprocess"]["std"], rtol=1e-5)
    assert torch.allclose(far["Xtr"], near["Xtr"], atol=1e-5) and far["Xtr"].dtype == torch.float32
    new = inference.prepare_input(_o2_meta(far), {"data": p.data_config(far)}, str(path))
    assert {r.tobytes() for r in far["Xte"].numpy()} <= {r.tobytes() for r in new.numpy()}


@pytest.mark.parametrize("kind", ["image", "timeseries", "segmentation", "reconstruction", "anomaly",
                                  "forecast", "graph", "gan"])  # fmt: skip
def test_bug_137_every_array_is_centred_before_it_becomes_float32(tmp_path, kind):
    """Was: the same cast came first in every loader, so a signal of 1 on a level of 1e8 vanished. The
    package has to centre in the same order."""
    from dlnet import array_data as A
    from dlnet import gan_data, inference

    rng, y = np.random.default_rng(0), np.arange(60) % 2
    shape = {"timeseries": (60, 20, 2), "graph": (60, 5, 3), "forecast": (400, 2)}.get(
        kind, (60, 8, 8)
    )
    X = rng.normal(size=shape)
    adj = np.tile(1.0 - np.eye(5), (60, 1, 1))

    def build(level):
        v = X + level
        if kind == "gan":
            np.savez(tmp_path / "g.npz", X=v)
            return {"X" + k[:2]: t for k, t in gan_data.load(tmp_path / "g.npz").items()}
        return {
            "image": lambda: A.build(v, y, "image", "classification"),
            "timeseries": lambda: A.build(v, y, "timeseries", "classification"),
            "segmentation": lambda: A.build_segmentation(v, (X > 0).astype(int)),
            "reconstruction": lambda: A.build_reconstruction(v),
            "anomaly": lambda: A.build_anomaly(v, y),
            "forecast": lambda: A.build_forecast(v, 8, 2),
            "graph": lambda: A.build_graph(np.concatenate([v, adj], 2), y, "classification"),
        }[kind]()  # fmt: skip

    near, far = build(0.0), build(1e8)
    assert far["Xtr"].dtype == torch.float32
    assert torch.allclose(far["Xtr"], near["Xtr"], atol=1e-3)
    if kind != "gan":
        name = "series" if kind == "forecast" else "X"
        path = _o2_npz(tmp_path, **{name: X + 1e8, **({"A": adj} if kind == "graph" else {})})
        got = inference.prepare_input(_o2_meta(far), {"data": {"x_key": name}}, str(path))
        rows = {r.tobytes() for r in got.numpy()}
        assert kind == "forecast" or {r.tobytes() for r in far["Xte"].numpy()} <= rows
        if kind == "forecast":  # the newest window; build() ends one horizon earlier
            assert np.allclose(got[0, :, :-2].numpy(), far["Xte"][-1, :, 2:].numpy(), atol=1e-5)


def test_bug_137_float32_images_are_standardised_as_before():
    """The nearest input that was right stays bit-identical: float32 arithmetic for float32 data."""
    from dlnet import array_data

    X = np.random.default_rng(0).integers(0, 255, (60, 8, 8, 3), dtype=np.uint8)
    d = array_data.build(X, np.arange(60) % 2, "image", "classification")
    f = np.ascontiguousarray(X.astype(np.float32).transpose(0, 3, 1, 2))
    tr = core.stratified_split(np.arange(60) % 2, "classification", 0)[0]
    mu = f[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = core.spread(f[tr], (0, 2, 3), keepdims=True)
    assert np.array_equal(d["Xtr"].numpy(), ((f[tr] - mu) / sd).astype(np.float32))


@pytest.mark.parametrize("plugin", ["image_classification", "timeseries", "image_segmentation", "graph",
                                    "recsys"])  # fmt: skip
def test_bug_138_the_group_key_keeps_groups_whole(tmp_path, monkeypatch, plugin):
    """Was: `--group-key patient` was accepted and ignored for these kinds: the images of one patient
    sat in training and test. The exported train.py makes the same split."""
    rng, who = np.random.default_rng(0), np.repeat(np.arange(30), 4)
    X, y = rng.normal(size=(120, 8, 8)), who % 2
    X[:, 0, 0] = who  # one pixel carries the patient, to read the split back
    arrays = {"X": X, "y": y}
    if plugin == "image_segmentation":
        arrays["y"] = (X > 0).astype(int)
    if plugin == "graph":
        arrays["A"] = np.tile(1.0 - np.eye(8), (120, 1, 1))
    if plugin == "recsys":
        arrays = {"ids": np.stack([who, rng.integers(0, 9, 120)], 1), "y": y}
    path = _o2_npz(tmp_path, **arrays, patient=who)
    p, d = _o2_load(path, "--group-key", "patient", plugin=plugin)
    at = (slice(None), 0) if plugin == "recsys" else (slice(None), 0, 0, 0) if d["Xtr"].dim() == 4 else (slice(None), 0, 0)  # fmt: skip
    seen = [set(np.round(d["X" + k][at].numpy(), 4).tolist()) for k in ("tr", "va", "te")]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert [len(s) for s in seen] == [18, 6, 6]
    assert p.profile(d)["problem_spec"]["independent_unit"] == "group (patient)"
    again, cfg = _o2_exported(p, d, path, tmp_path, monkeypatch)
    assert cfg["data"]["group_key"] == "patient"
    assert all(torch.equal(again[k], d[k]) for k in ("Xtr", "Xva", "Xte", "ytr", "yte"))
    with pytest.raises(SystemExit, match="nonexist"):  # a key that is not there is not ignored
        _o2_load(path, "--group-key", "nonexist", plugin=plugin)
    free = _o2_load(path, plugin=plugin)[0]  # without the option: the split by sample, as before
    assert free.name == plugin


def test_bug_138_without_the_option_nothing_changes(tmp_path):
    """The nearest legitimate input: a file with a `patient` array and no --group-key."""
    who = np.repeat(np.arange(30), 4)
    X = np.random.default_rng(0).normal(size=(120, 8, 8))
    p, d = _o2_load(_o2_npz(tmp_path, X=X, y=who % 2, patient=who))
    tr = core.stratified_split(who % 2, "classification", 0)[0]
    assert np.array_equal(d["y_raw"]["tr"], (who % 2)[tr]) and "group_key" not in d["keys"]
    assert p.profile(d)["problem_spec"]["independent_unit"] == "image"


@pytest.mark.parametrize("plugin", ["tabular", "hsi", "hsi_sr", "forecasting", "image_reconstruction",
                                    "anomaly"])  # fmt: skip
def test_bug_138_the_group_key_is_refused_where_no_split_by_groups_exists(tmp_path, plugin):
    path = _o2_npz(tmp_path, X=np.zeros((60, 8, 8)))
    with pytest.raises(CliError, match="--group-key") as e:
        _o2_load(path, "--group-key", "patient", plugin=plugin)
    assert e.value.error_id == "E-OPTION-VALUE"


@pytest.mark.parametrize("scale", [2, 4, 6])
def test_bug_139_gauss_degradation_of_an_even_scale_is_registered(scale):
    """Was: for an even scale the blur was centred on pixel `scale // 2`, half a pixel off the centre
    of the block, so interpolation was scored on a shifted image. Reference: the Gaussian weights of
    scipy at the distance of every pixel from the centre of the block."""
    from scipy.stats import norm

    from dlnet import hsi_sr_data as S

    n = 12 * scale
    ramp = torch.arange(float(n)).expand(1, 1, n, n).contiguous()
    up = S.upsample(S.degrade(ramp, scale, "gauss"), scale, "bicubic")
    m = 4 * scale
    assert abs((up - ramp)[..., m:-m, m:-m].mean().item()) < 1e-3
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(1, 2, n, n)).astype(np.float32))
    got = S.degrade(x, scale, "gauss")
    assert got.shape == (1, 2, 12, 12)
    pix = np.arange(n)
    for row, col in ((5, 6), (4, 7)):  # blocks whose window lies inside the image
        weight = []
        for b in (row, col):
            dist = pix - (b * scale + (scale - 1) / 2)
            w = norm.pdf(dist, scale=scale / 2) * (np.abs(dist) < scale)  # cut at 2 sigma
            weight.append(w / w.sum())
        want = np.einsum("chw,h,w->c", x[0].numpy(), *weight)
        assert np.allclose(got[0, :, row, col].numpy(), want, atol=1e-5)


def test_bug_139_odd_scales_and_bicubic_are_bit_identical():
    """The nearest inputs that were right: the formula of 2.19.1, written out."""
    from torch.nn import functional as F

    from dlnet import hsi_sr_data as S

    x = torch.from_numpy(np.random.default_rng(0).normal(size=(2, 3, 30, 30)).astype(np.float32))
    for s in (3, 5):
        r = int(np.ceil(s))
        g = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype) ** 2) / (2 * (s / 2) ** 2))
        g = g / g.sum()
        k = (g[:, None] * g[None, :]).expand(3, 1, -1, -1)
        blur = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k, groups=3)
        assert torch.equal(S.degrade(x, s, "gauss"), blur[..., s // 2 :: s, s // 2 :: s])
    for s in (2, 3, 5):
        want = F.interpolate(
            x, scale_factor=1 / s, mode="bicubic", align_corners=False, antialias=True
        )
        assert torch.equal(S.degrade(x, s), want)


def test_bug_140_a_graph_file_needs_its_adjacency(tmp_path, monkeypatch):
    """Was: without an array `A` the last N node features were taken for the adjacency matrix."""
    X, y = np.random.default_rng(0).normal(size=(60, 6, 16)), np.arange(60) % 2
    A = np.tile(1.0 - np.eye(6), (60, 1, 1))
    good = _o2_npz(tmp_path, X=X, y=y, A=A)
    p, d = _o2_load(good)  # more features than nodes, with `A`: works
    assert d["in_dim"] == 16
    again, _ = _o2_exported(p, d, good, tmp_path, monkeypatch)
    assert torch.equal(again["Xte"], d["Xte"])
    for bad in ({"adj": A}, {"A": A[:, :5, :5]}):
        path = _o2_npz(tmp_path, X=X, y=y, **bad)
        with pytest.raises(SystemExit, match=r"'A'.*\(60, 6, 6\)"):
            _o2_load(path, plugin="graph")
        with pytest.raises(SystemExit, match="'A'"):
            _o2_exported(p, d, path, tmp_path, monkeypatch)


def test_bug_141_labels_named_by_y_key_are_not_dropped(tmp_path):
    """Was: `--y-key labels` on a file with X and labels trained an autoencoder without the labels."""
    path = _o2_npz(
        tmp_path, X=np.random.default_rng(0).normal(size=(60, 8, 8)), labels=np.arange(60) % 2
    )
    with pytest.raises(CliError, match="--plugin image_classification") as e:
        _o2_load(path, "--y-key", "labels")
    assert e.value.error_id == "E-OPTION-VALUE"
    d = _o2_load(path, "--y-key", "labels", plugin="image_classification")[1]
    assert d["task"] == "classification"  # the command of the message works
    assert _o2_load(path)[1]["task"] == "reconstruction"  # and so does the autoencoder


@pytest.mark.parametrize(
    ("key", "group", "bad", "good"),
    [("wave", "recording", (60, 1, 400), (60, 400, 1)), ("points", "object", (60, 3, 256), (60, 256, 3))],
)  # fmt: skip
def test_bug_142_channels_first_audio_and_points_are_asked_about(tmp_path, key, group, bad, good):
    """Was: the question of BUG-093 never came for audio (N, C, T) and point sets (N, D, P)."""
    rng, y = np.random.default_rng(0), np.arange(60) % 2
    notes = []
    for shape in (bad, good):
        path = _o2_npz(tmp_path, **{key: rng.normal(size=shape), "y": y, group: np.arange(60)})
        notes.append([w for w in _o2_load(path)[1]["warnings"] if "transpose" in w])
    assert len(notes[0]) == 1 and f"{key}.transpose(0, 2, 1)" in notes[0][0]
    assert notes[1] == []
    if key == "points":  # a set of 10 items with 64 features each is no transposed point cloud
        path = _o2_npz(tmp_path, points=rng.normal(size=(60, 10, 64)), y=y, object=np.arange(60))
        assert not [w for w in _o2_load(path)[1]["warnings"] if "transpose" in w]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bug_143_statistics_of_long_series_and_point_sets_are_exact(dtype):
    """Was: the mean of a float32 (T, C) array is a running float32 sum: std 126 instead of 100 at
    400000 samples. Reference: scikit-learn's StandardScaler in float64."""
    from sklearn.preprocessing import StandardScaler

    from dlnet import array_data

    s = (101_325 + 100 * np.random.default_rng(0).normal(size=(400_000, 2))).astype(dtype)
    want = StandardScaler().fit(s[:240_000].astype(np.float64))
    pre = array_data.build_forecast(s, 4, 2)["preprocess"]
    assert np.allclose(pre["std"], want.scale_, rtol=1e-5)
    assert np.allclose(pre["mean"], want.mean_, atol=0.02)
    y = np.arange(2000) % 2
    d = array_data.build_points(s.reshape(2000, 200, 2), y, "classification")
    tr = core.stratified_split(y, "classification", 0)[0]
    want = StandardScaler().fit(s.reshape(2000, 200, 2)[tr].reshape(-1, 2).astype(np.float64))
    assert np.allclose(d["preprocess"]["std"], want.scale_, rtol=1e-5)


@pytest.mark.parametrize("builder", ["build", "finish"])
def test_bug_144_the_metric_does_not_depend_on_the_code_of_a_missing_class(builder):
    """Was: a class without training samples counted only when its code was not the last one."""
    from dlnet import array_data

    rng = np.random.default_rng(0)

    def primary(y):
        if builder == "build":
            return array_data.build(rng.normal(size=(100, 8, 8)), y, "image", "classification")[
                "primary"
            ]
        return array_data.build_points(rng.normal(size=(100, 9, 3)), y, "classification")["primary"]

    assert primary(np.repeat([0, 1, 2], [60, 39, 1])) == "balanced_accuracy"
    assert primary(np.repeat([0, 2, 1], [60, 39, 1])) == "balanced_accuracy"
    assert primary(np.repeat([0, 1, 2], [40, 30, 30])) == "accuracy"  # every class is there


def test_bug_145_byte_strings_are_read_as_text(tmp_path):
    """Was: labels of dtype S (HDF5, C) passed the design, and the exported train.py died in json.dumps
    after the training; texts of dtype S were read as "b'...'"."""
    from dlnet import array_data

    y, group = (
        np.array([b"cat", "caf\u00e9".encode()])[np.arange(60) % 2],
        np.arange(60).astype("S4"),
    )
    X = np.random.default_rng(0).normal(size=(60, 8, 8))
    _, d = _o2_load(_o2_npz(tmp_path, X=X, y=y))
    core.save_artifacts(torch.nn.Linear(1, 1), d, tmp_path)
    saved = json.loads((tmp_path / "preprocess.json").read_text(encoding="utf-8"))
    assert saved["classes"] == ["caf\u00e9", "cat"]
    text = np.array(["caf\u00e9", "tea"])[np.arange(60) % 2]
    parts = {}
    for name, t in (("U", text), ("S", np.char.encode(text, "utf-8"))):
        parts[name] = _o2_load(_o2_npz(tmp_path, text=t, y=y, document=group))[1]
    assert parts["S"]["preprocess"]["vocab"] == parts["U"]["preprocess"]["vocab"]
    assert torch.equal(parts["S"]["Xte"], parts["U"]["Xte"])
    assert parts["S"]["groups"]["te"].dtype.kind == "U"
    vocab = parts["U"]["preprocess"][
        "vocab"
    ]  # predict.py hands the array over as it is in the file
    assert np.array_equal(array_data.encode_text(np.char.encode(text, "utf-8"), vocab, 8),
                          array_data.encode_text(text, vocab, 8))  # fmt: skip
    with pytest.raises(CliError, match="utf-8"):
        _o2_load(_o2_npz(tmp_path, X=X, y=np.array([b"a", b"\xff\xfe"])[np.arange(60) % 2]))


def test_bug_146_a_text_model_runs_on_every_split(tmp_path):
    """Was: every --cv-splits split had its own vocabulary size, and the network of the first one was
    run on the others: IndexError, and the run counted as failed."""
    from dlnet import zoo
    from dlnet.design_run import _build_folds

    rng, n = np.random.default_rng(0), 120
    y = np.arange(n) % 2
    text = [" ".join(rng.choice(list("abcdefghij" if v else "klmnopqrst"), 5)) for v in y]
    text = [s + (chr(200 + i) if i % 3 == 0 else "") for i, s in enumerate(text)]
    path = _o2_npz(tmp_path, text=np.array(text), y=y, document=np.arange(n) // 2)
    for seed in range(6):
        argv = ("--max-len", "16", "--seed", str(seed), "--cv-splits", "3")
        p, d = _o2_load(path, *argv)
        folds, _ = _build_folds(p, _o2_args(path, *argv), d, 3)
        assert len(folds) == 3 and len({f["cards"][0] for f in folds}) == 1
        cfg = p.generate(p.profile(d), 1, 0)[0]
        for f in folds:
            zoo.build_model(cfg, d["in_dim"], d["out_dim"])(f["Xtr"])
        train = "".join(
            text[i] for i in np.flatnonzero(np.isin(np.arange(n) // 2, d["groups"]["tr"]))
        )
        assert set(d["preprocess"]["vocab"]) == set(train)  # still from the training documents only


def test_bug_147_an_hsi_package_remembers_its_arrays(tmp_path, monkeypatch):
    """Was: config.yaml of an hsi package had no cube_key, so predict.py could not read the training file
    and named an option it does not have."""
    from dlnet import inference

    gt = 1 + (np.add.outer(np.arange(24), np.arange(24)) // 4) % 3
    cube = np.random.default_rng(0).normal(size=(24, 24, 6)) + gt[..., None]
    path = _o2_npz(tmp_path, cube=cube, raw=2 * cube, gt=gt, other=gt[::-1])
    p, d = _o2_load(path, "--cube-key", "raw", "--gt-key", "gt", "--patch", "1")
    again, cfg = _o2_exported(p, d, path, tmp_path, monkeypatch)
    assert (cfg["data"]["cube_key"], cfg["data"]["gt_key"]) == ("raw", "gt")
    assert torch.equal(again["Xtr"].cube, d["Xtr"].cube)
    meta = _o2_meta(d)
    store = inference.prepare_input(meta, cfg, str(path))
    assert torch.equal(store.cube, d["Xtr"].cube)
    # a new scene with one cube of another name was read before, and still is
    lone = tmp_path / "scene.npy"
    np.save(lone, 2 * cube)
    assert torch.equal(inference.prepare_input(meta, cfg, str(lone)).cube, store.cube)
    np.savez(tmp_path / "two.npz", a=cube, b=cube)
    with pytest.raises(SystemExit, match="named 'raw'"):
        inference.prepare_input(meta, cfg, str(tmp_path / "two.npz"))
    with pytest.raises(SystemExit, match="save only one"):  # a package made without --cube-key
        inference.prepare_input(meta, {"data": {}}, str(tmp_path / "two.npz"))


@pytest.mark.parametrize("case", ["nan", "short", "long", "matrix"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_bug_148_group_ids_must_fit_the_samples(tmp_path, case, task):
    """Was: NaN ids or a list of another length gave an IndexError traceback; in a regression the samples
    without an id were left out without a word."""
    n = 120
    y = (
        np.arange(n) // 4 % 2
        if task == "classification"
        else np.random.default_rng(0).normal(size=n)
    )
    who = np.arange(n) // 4 * 1.0
    wave = np.random.default_rng(1).normal(size=(n, 64))
    assert len(_o2_load(_o2_npz(tmp_path, wave=wave, y=y, recording=who))[1]["ytr"]) == 72
    column = _o2_load(_o2_npz(tmp_path, wave=wave, y=y, recording=who[:, None]))[1]
    assert len(column["ytr"]) == 72  # (N, 1), as MATLAB writes it
    who = {"nan": np.where(who == 0, np.nan, who), "short": who[:60], "long": np.tile(who, 2),
           "matrix": np.stack([who, who], 1)}[case]  # fmt: skip
    with pytest.raises(SystemExit, match="NaN" if case == "nan" else "one id per sample"):
        _o2_load(_o2_npz(tmp_path, wave=wave, y=y, recording=who))


@pytest.mark.parametrize("plugin", ["timeseries", "image_classification", "pointset", "graph",
                                    "forecasting", "hsi", "hsi_sr"])  # fmt: skip
def test_bug_149_complex_arrays_are_refused(tmp_path, plugin):
    """Was: the imaginary part of complex signals (IQ, MRI) was thrown away."""
    z = np.random.default_rng(0).normal(size=(60, 8, 8)) + 1j
    y = np.arange(60) % 2
    arrays = {
        "timeseries": {"X": z, "y": y}, "image_classification": {"X": z, "y": y},
        "pointset": {"points": z, "y": y}, "graph": {"X": z, "A": np.ones((60, 8, 8)), "y": y},
        "forecasting": {"series": z.reshape(-1, 2)}, "hsi_sr": {"hr": z},
        "hsi": {"cube": z, "gt": 1 + np.arange(480).reshape(60, 8) % 3},
    }[plugin]  # fmt: skip
    with pytest.raises(REFUSED, match="complex"):
        _o2_load(_o2_npz(tmp_path, **arrays), plugin=plugin)


def test_bug_149_a_generator_refuses_complex_images(tmp_path):
    from dlnet import gan_data

    with pytest.raises(ValueError, match="complex"):  # `dlnet gan` turns it into its message
        gan_data.load(_o2_npz(tmp_path, X=np.ones((20, 8, 8)) * 1j))


_o2_y = np.arange(60) % 2


@pytest.mark.parametrize(
    ("task", "y", "says"),
    [("classification", np.eye(2)[_o2_y], "argmax"), ("multilabel", _o2_y, "multilabel"),
     ("multilabel", np.stack([_o2_y, 2 * _o2_y], 1), "0 and 1"), ("fusion", _o2_y, "hyperspectral"),
     ("regression", np.zeros((60, 8, 8)), "image_segmentation"),
     ("auto", np.arange(60).astype("datetime64[D]"), "datetime64")],
    ids=["one_hot", "one_column", "not_binary", "fusion", "mask", "dates"],
)  # fmt: skip
@pytest.mark.parametrize("plugin", ["image_classification", "audio", "text", "graph", "recsys"])
def test_bug_150_a_task_that_does_not_fit_y_is_a_message(tmp_path, plugin, task, y, says):
    """Was: `--task` with a target of another shape ended in an IndexError or TypeError traceback."""
    rng = np.random.default_rng(0)
    arrays = {
        "image_classification": {"X": rng.normal(size=(60, 8, 8))}, "audio": {"wave": rng.normal(size=(60, 32))},
        "text": {"text": np.array(["ab", "cd"])[_o2_y]}, "recsys": {"ids": rng.integers(0, 5, (60, 2))},
        "graph": {"X": rng.normal(size=(60, 5, 3)), "A": np.ones((60, 5, 5))},
    }[plugin]  # fmt: skip
    with pytest.raises(CliError, match=says):
        _o2_load(_o2_npz(tmp_path, **arrays, y=y), "--task", task, plugin=plugin)


def test_bug_150_a_task_that_fits_still_works(tmp_path):
    X, two = np.random.default_rng(0).normal(size=(60, 8, 8)), np.eye(2, dtype=int)[_o2_y]
    for task, y in (("classification", _o2_y), ("multilabel", two), ("multilabel", two.astype(bool)),
                    ("regression", _o2_y), ("regression", two)):  # fmt: skip
        assert _o2_load(_o2_npz(tmp_path, X=X, y=y), "--task", task)[1]["task"] == task


def test_bug_150_a_task_that_does_not_fit_the_table_is_a_message(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(
        "a,y,z\n" + "".join(f"{i * 0.37 % 1},{i % 2},{i // 2 % 2}\n" for i in range(60))
    )
    for argv, says in (
        (("--target", "y,z", "--task", "classification"), "one target column"),
        (("--target", "y", "--task", "multilabel"), "multilabel"),
    ):
        with pytest.raises(CliError, match=says):
            _o2_load(path, *argv)
    assert _o2_load(path, "--target", "y,z", "--task", "multilabel")[1]["out_dim"] == 2


@pytest.mark.parametrize(
    "argv",
    [("--frac", "0.6"), ("--frac", "60,20,20"), ("--frac", "0.1,abc,0.8"), ("--frac", "0,0.1,0.9"),
     ("--frac", "0.1,-0.1,1"), ("--split", "block", "--block-size", "0"), ("--pca", "-5"),
     ("--patch", "-1"), ("--lookback", "0"), ("--lookback", "-5"), ("--horizon", "0")],
    ids=lambda a: "".join(a),
)  # fmt: skip
def test_bug_151_impossible_option_values_are_refused(tmp_path, argv):
    """Was: a traceback (--frac 0.6, --block-size 0), or another value used in silence (--pca -5 = one
    component, --lookback 0 = 48, --horizon 0 = 12)."""
    rng = np.random.default_rng(0)
    if argv[0] in ("--lookback", "--horizon"):
        path = _o2_npz(tmp_path, series=rng.normal(size=1500))
    else:
        gt = 1 + (np.add.outer(np.arange(48), np.arange(48)) // 6) % 4
        path = _o2_npz(tmp_path, cube=rng.normal(size=(48, 48, 12)) + gt[..., None], gt=gt)
        argv = ("--patch", "5", *argv)
    with pytest.raises(CliError, match=argv[-2]) as e:
        _o2_load(path, *argv)
    assert e.value.error_id == "E-OPTION-VALUE"


def test_bug_151_the_smallest_possible_values_still_work(tmp_path):
    rng = np.random.default_rng(0)
    d = _o2_load(
        _o2_npz(tmp_path, series=rng.normal(size=200)), "--lookback", "1", "--horizon", "1"
    )[1]
    assert (d["info"]["lookback"], d["info"]["horizon"]) == (1, 1)
    d = _o2_load(_o2_npz(tmp_path, series=rng.normal(size=600)))[1]
    assert (d["info"]["lookback"], d["info"]["horizon"]) == (48, 12)
    gt = 1 + (np.add.outer(np.arange(48), np.arange(48)) // 6) % 4
    path = _o2_npz(tmp_path, cube=rng.normal(size=(48, 48, 12)) + gt[..., None], gt=gt)
    d = _o2_load(path, "--patch", "1", "--pca", "0", "--frac", "0.2,0.2")[1]  # the rest is the test
    assert d["in_dim"] == 12 and d["info"]["frac"] == [0.2, 0.2]


def test_bug_152_unusable_masks_get_a_true_message(tmp_path):
    """Was: a scikit-learn traceback (one class), "zero-size array to reduction operation" (every pixel
    ignored), and "must have one row per sample" for masks that have one."""
    X = np.random.default_rng(0).normal(size=(60, 8, 8, 1))
    mask = (X[..., 0] > 0).astype(int)
    for y, says in (
        (np.ones_like(mask), r"only one class \(1\)"), (-np.ones_like(mask), "no labelled pixel"),
        (np.where(mask, 0.5, 1.0), "whole"), (np.eye(3, dtype=int)[mask], r"\(N, H, W\)"),
        (mask[:50], "one row per sample"),
    ):  # fmt: skip
        with pytest.raises(REFUSED, match=says):
            _o2_load(_o2_npz(tmp_path, X=X, y=y), plugin="image_segmentation")
    want = _o2_load(_o2_npz(tmp_path, X=X, y=mask))[1]
    p, got = _o2_load(_o2_npz(tmp_path, X=X, y=mask[..., None]))  # the layout of Keras
    assert p.name == "image_segmentation" and torch.equal(got["yte"], want["yte"])
    floats = _o2_load(_o2_npz(tmp_path, X=X, y=np.where(mask, 1.0, np.nan) + (X[..., 0] > 1)))[1]
    assert floats["classes"] == [1, 2] and (floats["ytr"] == -100).any()  # NaN is an ignored pixel


@pytest.mark.parametrize("plugin", ["audio", "text", "graph", "recsys"])
def test_bug_154_a_guessed_task_is_questioned_for_every_kind(tmp_path, plugin):
    """Was: 25 species codes were fitted as a regression, with the warning only for images, series and
    tables."""
    rng, n = np.random.default_rng(0), 100
    X = {"audio": {"wave": rng.normal(size=(n, 64)), "recording": np.arange(n)},
         "text": {"text": np.array([f"t{i}" for i in range(n)]), "document": np.arange(n)},
         "graph": {"X": rng.normal(size=(n, 5, 3)), "A": np.ones((n, 5, 5))},
         "recsys": {"ids": rng.integers(0, 9, (n, 2))}}[plugin]  # fmt: skip
    codes = 10 * (np.arange(n) % 25) + 1
    asked = [
        [
            w
            for w in _o2_load(_o2_npz(tmp_path, **X, y=y), *argv)[1].get("warnings", [])
            if "--task" in w
        ]
        for y, argv in ((codes, ()), (codes, ("--task", "regression")), (rng.normal(size=n), ()))
    ]
    assert len(asked[0]) == 1 and "--task classification" in asked[0][0]
    assert asked[1:] == [[], []]  # not when the user chose, not for real numbers


def _o2_rank3(offset=0.0, shape=(400, 400, 8)):
    """A cube of multilinear rank (3, 3, 3) with unit spread around `offset`."""
    g = np.random.default_rng(0)
    a, b, c = (np.linalg.qr(g.normal(size=(k, 3)))[0] for k in shape)
    cube = np.einsum("ir,jr,kr->ijk", a, b, c - c.mean(axis=0))
    return cube / cube.std() + offset


def test_bug_318_the_rank_of_a_scene_survives_an_offset():
    """Was: the band means were running sums in float32; at an offset of 1e4 their error was larger
    than the scene itself, and a cube of rank (3, 3, 3) was reported as (1, 1, 1)."""
    from dlnet import hsi_data

    want = hsi_data.multilinear_rank(_o2_rank3())
    assert want == [3, 3, 3]
    assert hsi_data.multilinear_rank(_o2_rank3(1e4).astype("float32")) == want


def test_bug_318_the_rank_stays_within_the_size_of_the_mode():
    """Was: rounding in the cumulated energy gave rank 21 for a mode of 20 rows (energy=1)."""
    from dlnet import hsi_data

    for seed in range(20):
        cube = np.random.default_rng(seed).normal(size=(20, 20, 12)).astype("float32")
        rank = hsi_data.multilinear_rank(cube, energy=1.0)
        assert all(r <= n for r, n in zip(rank, cube.shape, strict=True)), rank


@pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "float16", "float32", "float64"])
def test_bug_318_the_rank_of_a_constant_cube_and_of_every_dtype(dtype):
    """Was: 0 / 0 with a RuntimeWarning for a constant cube; float16 raised a TypeError."""
    import warnings

    from dlnet import hsi_data

    ramp = np.outer(np.arange(1, 13), np.arange(1, 13))[..., None] * np.arange(1, 3)  # up to 288
    ramp = ramp // 2  # fits uint8
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert hsi_data.multilinear_rank(np.full((8, 8, 4), 3).astype(dtype)) == [1, 1, 1]
        want = hsi_data.multilinear_rank(ramp.astype("float64"))
        assert hsi_data.multilinear_rank(ramp.astype(dtype)) == want


# ----------------------------------------------------------------------------- BUG-302..317 (v2.19.2)
import http.server
import subprocess

from dlnet import cli_tools, doctor, envsetup, gpuenv, handover, netutil, selfmanage

_A6_ROOT = Path(__file__).resolve().parents[1]


def _a6_csv(path: Path, rows: int = 60) -> Path:
    lines = ["a,b,y"] + [f"{i * 0.1:.2f},{i * 0.2:.2f},{i % 2}" for i in range(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_bug_303_doctor_and_update_handle_html_and_incomplete_http_streams(monkeypatch, capsys):
    """Was: `doctor.check_update()` crashes with `JSONDecodeError` on HTTP 200 HTML (captive
    portal), and both `doctor.check_update()` and `dlnet update` crash with unhandled
    `http.client.IncompleteRead` / `BadStatusLine` tracebacks when an HTTP stream drops mid-body."""

    class FlakyHandler(http.server.BaseHTTPRequestHandler):
        mode = "html"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if FlakyHandler.mode == "html":
                body = b"<html><body>Captive portal</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif FlakyHandler.mode == "incomplete_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "5000")
                self.end_headers()
                self.wfile.write(b'{"tag_name": "v9.9.9"')
                self.close_connection = True
            elif FlakyHandler.mode == "incomplete_chunked":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nhello\r\n100\r\nshort")
                self.close_connection = True

    srv = http.server.HTTPServer(("127.0.0.1", 0), FlakyHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(
        netutil,
        "_open",
        lambda req, timeout: urllib.request.urlopen(f"http://127.0.0.1:{port}/x", timeout=timeout),
    )
    monkeypatch.setattr(
        selfmanage,
        "detect_install",
        lambda via=None: selfmanage._make("rpm", "/opt/dlnet", "test"),
    )
    try:
        FlakyHandler.mode = "html"
        checks = doctor.check_update()
        assert checks[0]["status"] == "warn" and checks[0]["fix"]

        FlakyHandler.mode = "incomplete_json"
        checks = doctor.check_update()
        assert checks[0]["status"] == "warn"
        assert cli.main(["update", "--check"]) == 2

        FlakyHandler.mode = "incomplete_chunked"
        monkeypatch.setattr(
            selfmanage,
            "check",
            lambda via=None: {
                "install": selfmanage._make("rpm", "/opt/dlnet", "test").to_dict(),
                "current": "2.19.1",
                "latest": "9.9.9",
                "status": "newer",
                "release": {
                    "version": "9.9.9",
                    "source": "github",
                    "assets": {
                        "DLNet-9.9.9-linux-x64.rpm": "https://example.com/a.rpm",
                        "SHA256SUMS-linux-x64.txt": "https://example.com/sums",
                    },
                },
            },
        )
        monkeypatch.setattr(
            netutil,
            "get_text",
            lambda url, timeout=15: ("a" * 64) + "  DLNet-9.9.9-linux-x64.rpm\n",
        )
        assert cli.main(["update", "--yes"]) == 2
        assert "nothing was installed" in capsys.readouterr().err
    finally:
        srv.shutdown()


@pytest.mark.parametrize(
    "argv",
    [
        ["ui", "--port", "-1", "--no-browser"],
        ["ui", "--port", "99999", "--no-browser"],
        ["serve", "--port", "-1", "--token", "t"],
        ["serve", "--port", "99999", "--token", "t"],
    ],
)
def test_bug_305_ui_and_serve_reject_out_of_range_ports_cleanly(argv, capsys):
    """Was: `dlnet ui --port` and `dlnet serve --port` pass out-of-range ports straight to
    `ports.in_use()` -> `socket.connect_ex()`, crashing with an unhandled `OverflowError`."""
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 2
    assert rc == 2
    assert "port" in capsys.readouterr().err.lower()


def test_bug_306_ctrl_c_during_selfcheck_and_doctor_returns_130(monkeypatch, tmp_path):
    """Was: `selfcheck()` and `doctor.check_smoke()` call `cli.main(['design', ...])`, which turns
    `KeyboardInterrupt` into return code 130; `selfcheck()` then crashes with `FileNotFoundError` on
    `leaderboard.json` (exit 2) and `doctor` reports a false `[fail] smoke design` (exit 1)."""
    from dlnet import design_run

    def interrupt(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "design", interrupt)
    monkeypatch.setattr(design_run, "design", interrupt)
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))

    rc_self = cli.main(["selfcheck"])
    assert rc_self == 130

    rc_doc = cli.main(["doctor", "--offline"])
    assert rc_doc == 130


def test_bug_307_paper_import_rejects_bad_init_args_and_dims_cleanly(tmp_path):
    """Was: `dlnet paper import` crashes with unhandled `JSONDecodeError` on invalid `--init-args`
    and unhandled `ValueError` on non-integer `--dims`."""
    base = [
        "paper",
        "import",
        "--official-root",
        str(tmp_path),
        "--repo",
        "https://example.com/repo",
        "--commit",
        "deadbeef",
        "--entry",
        "m.py:Net",
        "--name",
        "Net",
        "--out",
        str(tmp_path / "card.yaml"),
        "--classes",
        "2",
    ]
    with pytest.raises(CliError) as e1:
        cli.main([*base, "--dims", "3,8,8", "--init-args", "{bad"])
    assert e1.value.code == 2

    with pytest.raises(CliError) as e2:
        cli.main([*base, "--dims", "a,b"])
    assert e2.value.code == 2


def test_bug_308_corrupt_run_and_package_json_are_cli_errors_not_tracebacks(tmp_path):
    """Was: `dlnet latex`, `dlnet notebook`, `dlnet standalone`, and `dlnet plot show` crash with
    raw `json.JSONDecodeError` tracebacks on corrupt `leaderboard.json` or `config.yaml`."""
    bad_run = tmp_path / "run"
    bad_run.mkdir()
    (bad_run / "leaderboard.json").write_text("{not valid json", encoding="utf-8")
    bad_pkg = tmp_path / "pkg"
    bad_pkg.mkdir()
    (bad_pkg / "config.yaml").write_text("{not valid json", encoding="utf-8")
    csv = _a6_csv(tmp_path / "d.csv")

    for argv in (
        ["latex", str(bad_run)],
        ["notebook", str(bad_run), "--data", str(csv)],
        ["standalone", str(bad_pkg)],
        ["plot", "show", "ranking_bars", "--run", str(bad_run)],
    ):
        with pytest.raises(CliError) as e:
            cli.main(argv)
        assert e.value.code == 2, f"{argv} exited {e.value.code}"


def test_bug_311_hsi_sr_skill_does_not_claim_fusion_is_unbuilt():
    """Was: `dlnet/skills/dlnet-hsi-super-resolution/SKILL.md` tells AI agents that `--task fusion`
    is not built yet, contradicting the working `hsi_sr` fusion implementation and README/user-guide."""
    ap = cli.build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    task_act = next(a for a in sub.choices["design"]._actions if a.dest == "task")
    assert "fusion" in (task_act.choices or ())
    text = (_A6_ROOT / "dlnet" / "skills" / "dlnet-hsi-super-resolution" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "fusion data is not built yet" not in text.lower()
    assert "fusion data protocol is not built" not in text.lower()


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_bug_312_completion_includes_flags_for_ui_serve_and_mcp(shell):
    """Was: `dlnet completion bash|zsh|fish` generates from `cli_schema.commands()`, which omits
    `options` for `MANAGED` commands (`ui`, `serve`, `mcp`), so their completion only offers `-h`."""
    script = cli_tools.completion_script(shell)
    flag = "-l port" if shell == "fish" else "--port"
    stdio_flag = "-l stdio" if shell == "fish" else "--stdio"
    for cmd, expected in (("ui", flag), ("serve", flag), ("mcp", stdio_flag)):
        if shell == "fish":
            lines = [ln for ln in script.splitlines() if f"from {cmd}'" in ln]
            joined = "\n".join(lines)
        else:
            joined = next(ln for ln in script.splitlines() if f" {cmd})" in ln)
        assert expected in joined, (
            f"{shell} completion for `dlnet {cmd}` missing {expected}: {joined}"
        )


def test_bug_313_uninstall_does_not_report_done_for_non_empty_dot_dlnet(tmp_path, monkeypatch):
    """Was: `selfmanage.uninstall(yes=True)` marks `remove-empty-dir` as `done=True` even when
    `~/.dlnet` is non-empty (e.g., kept `env/`) and was not removed."""
    home = tmp_path / "home"
    (home / ".dlnet" / "env").mkdir(parents=True)
    (home / ".dlnet" / "env" / selfmanage.ENV_MARKER).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("DLNET_ENV_DIR", raising=False)
    monkeypatch.delenv("DLNET_GPU_ENV", raising=False)
    monkeypatch.delenv("DLNET_UI_STATE", raising=False)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: 0)
    monkeypatch.setattr(
        selfmanage, "detect_install", lambda via=None: selfmanage._make("pip", "/p", "test")
    )

    out = selfmanage.uninstall(yes=True, keep_clients=True, purge_env=False)
    assert (home / ".dlnet").exists()
    rem = [s for s in out["steps"] if s["action"] == "remove-empty-dir"]
    assert not any(s["done"] for s in rem), (
        f"reported done=True although ~/.dlnet still exists: {rem}"
    )


def _a6_noisy(monkeypatch):
    noisy = [[sys.executable, "-c", "print('Uninstalling dlnet-2.19.1:')"]]
    inst = selfmanage._make("npm", "/p", "test")
    inst.remove_cmd, inst.update_cmd = noisy, noisy
    monkeypatch.setattr(selfmanage, "detect_install", lambda via=None: inst)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "latest_release",
                        lambda kind: {"version": "9.9.9", "source": "npm", "assets": {}})  # fmt: skip


@pytest.mark.parametrize("cmd", ["uninstall", "update"])
def test_bug_314_json_stdout_is_only_json(cmd, tmp_path, monkeypatch, capfd):
    """Was: with `--yes --json` the package command inherits stdout, so its output comes before the JSON."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "ui.json"))
    _a6_noisy(monkeypatch)
    keep = ["--keep-clients"] if cmd == "uninstall" else []
    assert cli.main([cmd, "--yes", "--json", *keep]) == 0
    out = capfd.readouterr().out
    try:
        json.loads(out)
    except ValueError:
        pytest.fail(f"stdout is not JSON: {out[:80]!r}")


def test_bug_315_quadlet_instructions_copy_every_volume_unit():
    """Was: dlnet.container needs dlnet-colab.volume, but doc/install.md and the header of the unit do
    not copy it; the Quadlet generator then makes no dlnet.service."""
    unit = (_A6_ROOT / "packaging" / "container" / "dlnet.container").read_text(encoding="utf-8")
    needed = re.findall(r"^Volume=([\w-]+\.volume):", unit, re.MULTILINE)
    assert needed
    doc = (_A6_ROOT / "doc" / "install.md").read_text(encoding="utf-8")
    copy = next(ln for ln in doc.splitlines() if ln.startswith("cp packaging/container/dlnet.con"))
    missing = [v for v in needed if v not in copy and "*" not in copy]
    assert not missing, f"doc/install.md does not copy {missing}"


def test_bug_316_env_setup_without_pip_names_pip(tmp_path, monkeypatch):
    """Was: in an environment without pip (`uv venv`, `uv tool install`) `env setup` blames the wheel
    index and tells the user to try another --wheel."""
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    gpu = {"index": 0, "name": "RTX 3060", "memory_mb": 12288, "driver": "620.85"}
    scan = {"kind": "cuda", "gpus": [gpu], "cuda_max": 13.5, "torch": "2.15.0",
            "env_dir": str(tmp_path / "env")}  # fmt: skip
    monkeypatch.setattr(envsetup, "scan", lambda: scan)
    monkeypatch.setattr(envsetup, "probe_torch", lambda *a, **k: {"version": "2.15.0+cpu"})
    monkeypatch.setattr(envsetup, "_run", lambda cmd, timeout=30, env=None: (
        1, f"{sys.executable}: No module named pip"))  # fmt: skip
    with pytest.raises(envsetup.EnvError) as e:
        envsetup.setup(log=lambda m: None)
    assert "does not offer" not in str(e.value), str(e.value)


def test_bug_317_cut_download_is_reported_as_interrupted(tmp_path, monkeypatch, capsys):
    """Was: a connection that closes early (Content-Length not reached) ends as `sha256 mismatch`, which
    reads like a tampered release, not as `the download stopped`."""
    import hashlib

    body, name = b"x" * 300_000, "DLNet-9.9.9-linux-x64.rpm"

    class Cut(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            sums = f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode()
            whole, sent = (sums, sums) if "SUMS" in self.path else (body, body[:100_000])
            self.send_response(200)
            self.send_header("Content-Length", str(len(whole)))
            self.end_headers()
            self.wfile.write(sent)
            self.close_connection = True

    srv = http.server.HTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    monkeypatch.setattr(netutil, "_open", lambda req, timeout: urllib.request.urlopen(
        base + req.full_url.rsplit("/", 1)[1], timeout=timeout))  # fmt: skip
    monkeypatch.setattr(selfmanage, "detect_install",
                        lambda via=None: selfmanage._make("rpm", "/opt/dlnet", "test"))  # fmt: skip
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "platform_tag", lambda: ("linux", "x64"))
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: pytest.fail("installed a cut file"))
    assets = {n: "https://example.com/" + n for n in (name, "SHA256SUMS-linux-x64.txt")}
    monkeypatch.setattr(selfmanage, "latest_release",
                        lambda kind: {"version": "9.9.9", "source": "github", "assets": assets})  # fmt: skip
    try:
        assert cli.main(["update", "--yes"]) == 2
    finally:
        srv.shutdown()
    err = capsys.readouterr().err
    assert "mismatch" not in err and "download stopped" in err, err


def test_bug_302_podman_commands_of_the_docs_keep_the_folder_owner():
    """Was: the image runs as uid 1000, but the documented rootless `podman run` with a mounted folder
    had no `--userns=keep-id`: `Permission denied` on /workspace, for `design` after the whole search."""
    keep = "--userns=keep-id:uid=1000,gid=1000"
    linux = re.compile(r"podman run .*(\./work|\"\$PWD\"):/workspace:Z")  # :Z = the Linux form
    seen = 0
    for name in ("README.md", "doc/install.md", "doc/ui.md", "Containerfile"):
        for line in (_A6_ROOT / name).read_text(encoding="utf-8").splitlines():
            if linux.search(line):
                seen += 1
                assert keep in line, f"{name}: {line}"
    assert seen >= 6


def test_bug_302_a_container_says_how_to_make_the_folder_writable(monkeypatch, capsys):
    """Was: in the container `Permission denied` only said to free space or choose another --out."""

    def denied(argv):
        raise PermissionError(13, "Permission denied", "/workspace/data")

    monkeypatch.setattr(cli, "_main", denied)
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    with pytest.raises(CliError):
        cli.main(["info"])
    err = capsys.readouterr().err
    assert "keep-id:uid=1000,gid=1000" in err and "podman unshare chown -R 0:0" in err
    monkeypatch.delenv("DLNET_CONTAINER")  # outside a container the hint would be wrong
    with pytest.raises(CliError):
        cli.main(["info"])
    assert "podman" not in capsys.readouterr().err


def test_bug_303_a_page_that_is_not_an_answer_falls_back_to_the_release_page(monkeypatch):
    """Was: only an OSError of the API tried the release page; a cut or HTML answer raised."""
    monkeypatch.setattr(
        netutil, "final_url", lambda url: "https://github.com/x/releases/tag/v9.9.9"
    )
    for bad in (http.client.IncompleteRead(b"x"), json.JSONDecodeError("Expecting value", "<", 0)):

        def get(url, bad=bad):
            raise bad

        monkeypatch.setattr(netutil, "get_json", get)
        assert selfmanage.latest_release("rpm")["version"] == "9.9.9"
        with pytest.raises(OSError, match="cut|login page"):  # gpuenv.wheel_spec catches OSError
            selfmanage.release_for_version("9.9.9")
    monkeypatch.setattr(netutil, "get_json", lambda url: ["not", "an", "object"])
    with pytest.raises(OSError, match="login page"):
        selfmanage.latest_release("npm")


def _a6_env_setup(monkeypatch, env_dir, pip=(0, "ok"), available=True, matmul="1.0"):
    """`envsetup.setup("cu134")` with a fake nvidia-smi, pip and torch probe."""
    monkeypatch.setenv("DLNET_ENV_DIR", str(env_dir))
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)

    def fake_run(cmd, timeout=30, env=None):
        if cmd[0] == "nvidia-smi":
            return 0, "0, RTX 3060, 12288, 620.85\n" if len(cmd) > 1 else "| CUDA Version: 13.5 |"
        if "pip" in cmd:
            if "--dry-run" in cmd:
                return 0, "ok"
            to = Path(cmd[cmd.index("--target") + 1])
            (to / "torch").mkdir(parents=True, exist_ok=True)
            (to / "torch" / "new.py").write_text("new", encoding="utf-8")
            (to / "six.py").write_text("new", encoding="utf-8")
            return pip
        if (
            "-c" in cmd and "import json,torch" in cmd[cmd.index("-c") + 1]
        ):  # -P may precede -c (BUG-324)
            return 0, json.dumps({"version": "2.15.0+cu134", "cuda_build": None, "hip_build": None,
                                  "available": available, "devices": ["RTX"]})  # fmt: skip
        return 0, matmul

    monkeypatch.setattr(envsetup, "_run", fake_run)
    return envsetup.setup(wheel="cu134", log=lambda m: None)


def _a6_old_env(env_dir):
    (env_dir / "torch").mkdir(parents=True)
    (env_dir / "torch" / "old.py").write_text("old", encoding="utf-8")
    (env_dir / "six.py").write_text("old", encoding="utf-8")
    (env_dir / "mine.py").write_text("mine", encoding="utf-8")
    (env_dir / envsetup.MARKER).write_text('{"wheel": "cu126"}', encoding="utf-8")


@pytest.mark.parametrize(
    "fault", [{"pip": (1, "No space left")}, {"available": False}, {"matmul": "0.0"}]
)
def test_bug_304_a_failed_env_setup_leaves_the_working_environment(tmp_path, monkeypatch, fault):
    """Was: pip wrote over the environment in use, whose marker stayed: after a failed check DLNet went
    on importing a torch that was half replaced or known not to work."""
    env = tmp_path / "env"
    _a6_old_env(env)
    before = {p.relative_to(env): p.is_file() and p.read_text() for p in env.rglob("*")}
    with pytest.raises(envsetup.EnvError, match="still the one from before"):
        _a6_env_setup(monkeypatch, env, **fault)
    assert {p.relative_to(env): p.is_file() and p.read_text() for p in env.rglob("*")} == before
    with pytest.raises(envsetup.EnvError) as e:  # nothing was there: no such promise
        _a6_env_setup(monkeypatch, tmp_path / "fresh", **fault)
    assert "from before" not in str(e.value) and not list((tmp_path / "fresh").iterdir())


def test_bug_304_a_good_env_setup_replaces_the_old_packages(tmp_path, monkeypatch):
    env = tmp_path / "env"
    _a6_old_env(env)
    assert _a6_env_setup(monkeypatch, env)["verified"] is True
    assert sorted(p.name for p in env.iterdir()) == [envsetup.MARKER, "mine.py", "six.py", "torch"]
    assert [p.name for p in (env / "torch").iterdir()] == ["new.py"]
    assert (env / "six.py").read_text() == "new" and (env / "mine.py").read_text() == "mine"
    assert json.loads((env / envsetup.MARKER).read_text())["wheel"] == "cu134"


def test_bug_305_valid_ports_still_parse():
    ap = cli.build_parser()
    for argv in (["ui"], ["serve"], ["ide", "start"], ["example", "open", "x"]):
        for port in (0, 65535):
            assert ap.parse_args([*argv, "--port", str(port)]).port == port
        with pytest.raises(SystemExit):
            ap.parse_args([*argv, "--port", "65536"])


def test_bug_306_a_failed_selfcheck_says_so(monkeypatch, capsys):
    """Was: a design that failed ended as `file not found: .../leaderboard.json`."""
    monkeypatch.setattr(cli, "main", lambda argv: 4)
    assert cli.selfcheck() == 1
    assert "selfcheck FAILED" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [["--init-args", "[1]"], ["--dims", "3,0,8"]])
def test_bug_307_paper_import_wants_an_object_and_positive_sizes(tmp_path, bad):
    base = ["paper", "import", "--official-root", str(tmp_path), "--repo", "r", "--commit", "c"]
    base += ["--entry", "m.py:Net", "--name", "N", "--out", str(tmp_path / "c.yaml")]
    with pytest.raises(CliError) as e:
        cli.main([*base, "--classes", "2", "--dims", "3,8,8", *bad])
    assert e.value.code == 2 and bad[0] in e.value.message


def test_bug_307_good_init_args_reach_the_importer(tmp_path, monkeypatch):
    from dlnet import paper_import

    seen = []

    def draft(off, root, kind, dims, *a, **k):
        seen.append((off["init_args"], dims))
        raise paper_import.ImportUnsupported("stop here")

    monkeypatch.setattr(paper_import, "draft", draft)
    argv = [
        "paper",
        "import",
        "--official-root",
        "x",
        "--repo",
        "r",
        "--commit",
        "c",
        "--entry",
        "m:N",
    ]
    argv += ["--name", "N", "--out", str(tmp_path / "c.yaml"), "--classes", "2"]
    assert cli.main([*argv, "--dims", "3, 8,8", "--init-args", '{"depth": 2}']) == 1
    assert seen == [({"depth": 2}, [3, 8, 8])]


def test_bug_308_a_json_file_that_holds_no_object_is_named(tmp_path):
    from dlnet.cli_util import read_json_object

    f = tmp_path / "leaderboard.json"
    for text in ("[1]", "{cut", "\udcff"):
        f.write_bytes(text.encode("utf-8", "surrogateescape"))
        with pytest.raises(CliError, match="leaderboard.json") as e:
            read_json_object(f)
        assert e.value.code == 2
    f.write_text('{"top_k": []}', encoding="utf-8")
    assert read_json_object(f) == {"top_k": []}


_A6_LONG = "import sys; from dlnet import cli; cli._main = lambda argv: print('x\\n' * {n}) or {rc}; sys.exit(cli.main([]))"


@pytest.mark.parametrize("unbuffered", ["", "1"])  # the images set PYTHONUNBUFFERED=1
@pytest.mark.parametrize(("n", "rc"), [(200_000, 0), (1, 0), (1, 3)])
def test_bug_309_a_reader_that_left_ends_the_command_quietly(n, rc, unbuffered):
    """Was: `dlnet toolbox list | head -n 1` ended in a BrokenPipeError traceback. The reader is closed
    before the program starts, so no timing decides: the long text fails in `print`, the short one only
    in the last flush."""
    r, w = os.pipe()
    os.close(r)
    env = {**os.environ, "PYTHONUNBUFFERED": unbuffered}
    try:
        p = subprocess.run([sys.executable, "-c", _A6_LONG.format(n=n, rc=rc)], stdout=w,
                           stderr=subprocess.PIPE, text=True, timeout=120, cwd=_A6_ROOT, check=False, env=env)  # fmt: skip
    finally:
        os.close(w)
    want = rc if rc and not unbuffered else 141  # buffered: the failure of the command is kept
    assert (p.returncode, p.stderr) == (want, "")


def test_bug_309_a_broken_pipe_of_something_else_is_not_hidden(monkeypatch):
    import contextlib
    import io

    def child_died(argv):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli, "_main", child_died)
    with pytest.raises(BrokenPipeError):  # stdout itself is fine
        cli.main([])
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(BrokenPipeError):
        cli.main([])  # a stream without a file
    monkeypatch.setattr(sys, "stdout", sys.stderr)  # what `dlnet mcp --stdio` does
    with pytest.raises(BrokenPipeError):
        cli.main([])


def _a6_gpu_setup(monkeypatch, g, venv_mode, pip_calls):
    scan = {"kind": "cuda", "gpus": [{"index": 0, "name": "RTX", "driver": "1"}], "cuda_max": 13.5,
            "torch": "2.15.0", "env_dir": str(g)}  # fmt: skip
    monkeypatch.setenv("DLNET_GPU_ENV", str(g))
    monkeypatch.setenv("DLNET_WHEEL", "/x/dlnet.whl")
    monkeypatch.setattr(envsetup, "scan", lambda: scan)
    monkeypatch.setattr(gpuenv, "system_python", lambda: ["python3"])
    monkeypatch.setattr(gpuenv, "_free_gb", lambda d: 99.0)
    probe = {"version": "2.15.0+cu134", "available": True, "devices": ["RTX"]}
    monkeypatch.setattr(envsetup, "probe_torch", lambda *a, **k: probe)
    monkeypatch.setattr(envsetup, "_matmul", lambda *a, **k: True)

    def fake_run(cmd, timeout=30, env=None):
        if "venv" in cmd:
            (g / "bin").mkdir(parents=True)
            (g / "bin" / "python").symlink_to(sys.executable)
            (g / "bin").chmod(venv_mode)
        elif "pip" in cmd:
            pip_calls.append(cmd)
        return 0, "ok"

    monkeypatch.setattr(envsetup, "_run", fake_run)
    return gpuenv.setup(log=lambda m: None)


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_bug_310_env_setup_makes_a_gpu_environment_that_is_used(tmp_path, monkeypatch, capsys):
    """Was: with a `bin/` that everybody can write, `env setup`, `env status` and `doctor` said ready while
    every command refused the environment and ran on the CPU; setting it up again changed nothing."""
    g = tmp_path / "gpu"
    old_umask = os.umask(0)  # the marker is writable by everybody as well
    try:
        _a6_gpu_setup(monkeypatch, g, 0o777, [])
        assert gpuenv.state()["state"] == "ready"
        started = []
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(handover.os, "execve", lambda *a: started.append(a))
        handover.maybe(["design"])
        assert started and capsys.readouterr().err == ""
        (g / "bin").chmod(0o777)  # spoiled later: reported as handover sees it, and repaired
        handover.maybe(["design"])
        assert len(started) == 1 and "writable by everybody" in capsys.readouterr().err
        assert gpuenv.state()["state"] == "broken"
        monkeypatch.delattr(sys, "frozen")
        _a6_gpu_setup(monkeypatch, g, 0o755, [])
        assert gpuenv.state()["state"] == "ready"
    finally:
        os.umask(old_umask)


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_bug_310_a_disk_without_permissions_is_refused_before_the_download(tmp_path, monkeypatch):
    """A disk mounted with mode 0777 for everything (NTFS, exFAT): chmod changes nothing there."""
    calls = []
    monkeypatch.setattr(
        Path, "chmod", lambda self, mode: os.chmod(self, mode) if mode & 2 else None
    )
    with pytest.raises(envsetup.EnvError, match="writable by everybody.*DLNET_GPU_ENV"):
        _a6_gpu_setup(monkeypatch, tmp_path / "gpu", 0o777, calls)
    assert calls == []


def test_bug_312_bash_completion_offers_files_where_no_option_is_typed(tmp_path):
    """Was: with the script loaded, `dlnet design --data da<TAB>` offered nothing."""
    import shutil

    if not shutil.which("bash"):
        pytest.fail("bash is needed")
    script = cli_tools.completion_script("bash")
    assert "complete -o default -F _dlnet dlnet" in script

    def words(*line):
        code = (
            f'{script}\nCOMP_WORDS=("$@"); COMP_CWORD=$(($#-1)); _dlnet; echo "${{COMPREPLY[*]}}"'
        )
        return subprocess.run(["bash", "-c", code, "_", *line], capture_output=True, text=True,
                              check=True).stdout.split()  # fmt: skip

    assert words("dlnet", "design", "--data", "da") == []  # empty: bash completes the file name
    assert words("dlnet", "design", "--data", "") == []
    assert words("dlnet", "design", "--targ") == ["--target", "--target-cost"]
    assert "--port" in words("dlnet", "ui", "")


def test_bug_313_the_empty_folder_is_still_removed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("DLNET_ENV_DIR", "DLNET_GPU_ENV", "DLNET_UI_STATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    inst = selfmanage._make("portable", "/p", "test")
    monkeypatch.setattr(selfmanage, "detect_install", lambda via=None: inst)
    home = tmp_path / ".dlnet"
    home.mkdir()
    (home / "ui.json").write_text("{}", encoding="utf-8")
    (home / "projects.json").write_text("[]", encoding="utf-8")
    assert cli.main(["uninstall", "--keep-clients"]) == 0  # the plan says it as well
    assert "keep-dir" in capsys.readouterr().out
    assert cli.main(["uninstall", "--yes", "--keep-clients"]) == 0
    out = capsys.readouterr().out
    assert "not empty: projects.json" in out and "remove-empty-dir" not in out and home.exists()
    (home / "projects.json").unlink()
    (home / "ui.json").write_text("{}", encoding="utf-8")
    assert "remove-empty-dir" in str(selfmanage.uninstall(keep_clients=True)["steps"])
    assert cli.main(["uninstall", "--yes", "--keep-clients"]) == 0
    assert "[done ] remove-empty-dir" in capsys.readouterr().out and not home.exists()


def test_bug_316_without_pip_uv_is_the_command(monkeypatch):
    """Was: update and uninstall printed (and ran) `python -m pip` in an environment made by uv."""
    monkeypatch.setattr(selfmanage.importlib.util, "find_spec", lambda name: None)
    inst = selfmanage._make("pip", "/p", "test")
    assert inst.remove_cmd == [["uv", "pip", "uninstall", "--python", sys.executable, "dlnet"]]
    assert inst.update_cmd[0][:5] == ["uv", "pip", "install", "--python", sys.executable]
    monkeypatch.undo()
    assert selfmanage._make("pip", "/p", "t").remove_cmd[0][1:4] == ["-m", "pip", "uninstall"]


def test_bug_317_download_accepts_an_answer_without_a_length(tmp_path, monkeypatch):
    """The nearest good input: a chunked answer has no Content-Length."""
    import email.message
    import io

    class Answer(io.BytesIO):
        headers = email.message.Message()

    monkeypatch.setattr(netutil, "_open", lambda req, timeout: Answer(b"abc"))
    assert netutil.download("https://x/f", tmp_path / "f").read_bytes() == b"abc"


# ================================================================ bug hunt 2.19.1, core (BUG-126..135)
def _hunt_xy(n=200):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5))
    return X, X[:, 0] * 2 + np.sin(3 * X[:, 1]) + 0.1 * rng.normal(size=n)


def _hunt_csv(path, X, y):
    import pandas as pd

    pd.DataFrame(X, columns=list("abcde")).assign(y=y).to_csv(path, index=False)
    return str(path)


def _hunt_design(csv, out, *extra, budget="40ep", zoo="0", topk="2"):
    argv = ["design", "--data", csv, "--target", "y", "--out", str(out), "--budget", budget]
    argv += ["--per-family", "1", "--zoo", zoo, "--topk", topk, *extra]
    assert cli.main(argv) == 0
    return json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("part", ["test labels", "test inputs", "validation inputs"])
def test_bug_126_the_cache_does_not_answer_for_other_data(part, tmp_path):
    """Was: the scores of the old validation / test rows were returned for a corrected data file."""
    X, y = _hunt_xy()
    old = core.prepare(X, y, "regression")
    X2, y2 = X.copy(), y.copy()
    if part == "test labels":
        y2[old["split"]["test"]] += 50
    else:
        X2[old["split"]["test" if part == "test inputs" else "val"]] = 0
    new = core.prepare(X2, y2, "regression")
    cfg = {"family": "mlp"}
    key = search.RunCache.key(cfg, old, 1, 4)
    assert key != search.RunCache.key(cfg, new, 1, 4)
    # the same data read again still finds its runs, and an entry under an old key only misses
    assert key == search.RunCache.key(cfg, core.prepare(X, y, "regression"), 1, 4)
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"60688ebdcbb2": {"val": 1.0, "test": {}, "secs": 1}}), "utf-8")
    assert search.RunCache(path).get(key) is None


def test_bug_126_the_cache_sees_the_input_of_the_network():
    """Was: the key was made of the view for the classical models; for texts that is a bag of words,
    and for a scene the centre pixels, so another word order or other neighbours were the same data."""
    from dlnet import array_data

    y = np.arange(80) % 2
    text = [("good not bad" if i % 2 else "fine day here") + f" w{i % 7}" for i in range(80)]
    back = [" ".join(reversed(t.split())) for t in text]
    a, b = (array_data.build_text(np.array(t), y, "classification") for t in (text, back))
    assert np.allclose(a["Xnp"]["tr"], b["Xnp"]["tr"])
    assert search.RunCache.key({}, a, 0, 4) != search.RunCache.key({}, b, 0, 4)

    def scene(value):
        cube = torch.zeros(9, 9, 2)
        cube[0, 0] = value  # no centre pixel, but inside the patch of the first one
        d = {k: hsi_data.PatchStore(cube, [0, 4], [0, 4], 3) for k in ("Xtr", "Xva", "Xte")}
        return {**d, "y_raw": {k: np.array([0, 1]) for k in ("tr", "va", "te")}}

    keys = [search.RunCache.key({}, scene(v), 0, 4) for v in (0.0, 0.0, 1.0)]
    assert keys[0] == keys[1] != keys[2]


def test_bug_127_a_test_score_that_is_not_finite_does_not_end_the_design(tmp_path):
    """Was: one test row of 1e30 ended a finished design with KeyError 'rmse' (2.19.0 finished)."""
    X, y = _hunt_xy()
    te = core.stratified_split(y.astype(np.float32), "regression", 0)[2]
    X[te[0], 2] = 1e30
    csv = _hunt_csv(tmp_path / "a.csv", X, y)
    board = _hunt_design(csv, tmp_path / "o", budget="400ep", zoo="12", topk="6")
    assert len(board["top_k"]) == 6
    assert any(r["test"]["rmse"] is None for r in board["top_k"])
    assert not board["verdict"]["beats_reference"]


@pytest.mark.parametrize("task, primary, keys", [
    ("regression", "neg_rmse", {"rmse", "r2", "score"}),
    ("classification", "accuracy", {"accuracy", "balanced_accuracy", "kappa", "score"}),
    ("anomaly", "auroc", {"auroc", "average_precision", "score"}),
])  # fmt: skip
def test_bug_127_a_diverged_model_has_every_metric_as_nan(task, primary, keys):
    """Was: only the name of the ranking score and "score" were there, so a mean over runs failed."""

    class NanNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return torch.full((len(x), 2 if task != "regression" else 1), float("nan"))

    y = np.array([0, 1, 0, 1])
    data = {"Xtr": torch.zeros(4, 2), "ytr": torch.zeros(4), "Xva": torch.zeros(4, 2), "y_raw": {"va": y},
            "task": task, "primary": primary, "y_mean": 0.0, "y_std": 1.0}  # fmt: skip
    tr = core.Trainer(NanNet(), data, device="cpu")
    got = tr.evaluate("va")
    assert set(got) == keys and all(np.isnan(v) for v in got.values()) and tr.last_pred is None


def test_bug_127_a_comparison_without_a_finite_test_score_says_so(monkeypatch):
    """Was: diffusion against a baseline whose test score is NaN read "no difference beyond the noise"."""
    import types

    def runs(cfg, *a, ran, **kw):
        ran += [0, 1, 2]
        v = float("nan") if cfg.get("diffusion") else 30.0
        return [30.0] * 3, [dict.fromkeys(search.COMPARE_KEYS, v)] * 3, 1.0, 1

    monkeypatch.setattr(search, "eval_runs", runs)
    monkeypatch.setattr(
        search,
        "_new_trainer",
        lambda *a: types.SimpleNamespace(epochs_done=0, eval_cost=lambda s="va": 0.0),
    )
    rows = [{"cfg": {"family": f, "flops": 1, **d}, "epochs": 4, "val_mean": 30.0}
            for f, d in (("d", {"diffusion": {"steps": 2}}), ("b", {}))]  # fmt: skip
    folds = [{"yva": [0] * 9, "yte": [0] * 9}]
    out = search.compare_diffusion(rows, {}, folds, None, float("inf"), log=lambda *a: None)
    assert out["verdict"] == "not reliable: a score is not finite"


# scores of a scorer with 1.7 standard deviations between two classes, on many evaluation sets
def _simulated_scores(metric, pos, neg, trials=1500):
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

    rng = np.random.default_rng(0)
    y = np.r_[np.ones(pos, int), np.zeros(neg, int)]
    fn = {"auroc": roc_auc_score, "average_precision": average_precision_score,
          "balanced_accuracy": lambda t, s: balanced_accuracy_score(t, s > 0.85)}[metric]  # fmt: skip
    return y, [fn(y, rng.normal(size=len(y)) + 1.7 * y) for _ in range(trials)]


@pytest.mark.parametrize("metric", ["balanced_accuracy", "auroc", "average_precision"])
@pytest.mark.parametrize("pos, neg", [(10, 190), (20, 980), (50, 50)])
def test_bug_128_the_noise_follows_the_class_sizes(metric, pos, neg):
    """Was: sqrt(p (1 - p) / n) for every metric, 2 to 6 times too small when one class is rare, so
    wins on unbalanced data were declared too easily."""
    y, scores = _simulated_scores(metric, pos, neg)
    r = {"val_mean": float(np.mean(scores)), "val_std": 0.0, "n_seeds": 3}
    data = {"yva": y, "y_raw": {"va": y}, "primary": metric}
    search.annotate_noise([r], data)
    assert 0.8 < r["val_noise"] / np.std(scores) < 1.35


def test_bug_128_the_noise_of_a_macro_f1():
    """Was: sqrt(p (1 - p) / n) with n = all samples, although a rare label decides the error."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = np.zeros((300, 4), int)
    for k, n in enumerate((8, 20, 150)):  # the last label never occurs in this part of the split
        y[rng.permutation(300)[:n], k] = 1
    scores = []
    for _ in range(1500):
        p = np.zeros_like(y)
        for k, n in enumerate((8, 20, 150)):  # recall 0.7 and, on average, as many false alarms
            p[:, k] = np.where(
                y[:, k], rng.random(300) < 0.7, rng.random(300) < 0.3 * n / (300 - n)
            )
        scores.append(f1_score(y, p, average="macro", zero_division=0))
    got = search.sampling_noise(float(np.mean(scores)), "f1_macro", 300, y)
    assert 0.8 < got / np.std(scores) < 1.35


def test_bug_128_plain_accuracy_and_equal_classes_keep_their_noise():
    """The other side: nothing changes for accuracy, for equal classes, or without labels."""
    rare = np.r_[np.ones(5, int), np.zeros(95, int)]
    assert search.sampling_noise(0.9, "accuracy", 100, rare) == pytest.approx(0.03)
    even = torch.tensor([0, 1, 2, 3] * 25)
    for y in (even, None):
        assert search.sampling_noise(0.9, "balanced_accuracy", 100, y) == pytest.approx(0.03)
    # labels the formula has no use for: one class only, no positive label at all
    one, none = np.zeros(100, int), np.zeros((100, 3), int)
    assert search.sampling_noise(0.9, "auroc", 100, one) == pytest.approx(0.03)
    assert search.sampling_noise(0.9, "f1_macro", 100, none) == pytest.approx(0.03)


def test_bug_128_the_labels_reach_the_verdict_of_an_export(tmp_path, monkeypatch):
    """Was: the verdict of an unbalanced table compared the margins with the noise of an accuracy."""
    X, y = _hunt_xy()
    rare = (y > np.quantile(y, 0.93)).astype(int)
    real, seen = search.sampling_noise, []

    def spy(score, primary, n, y=None):
        seen.append((primary, None if y is None else len(y)))
        return real(score, primary, n, y)

    csv = _hunt_csv(tmp_path / "a.csv", X, rare)
    board = _hunt_design(csv, tmp_path / "o")
    assert board["metric"] == "balanced_accuracy"
    v = board["verdict"]
    d = core.prepare(core.load_csv(csv, "y")[0], rare, "classification")
    for part, key, score in (("va", "val_noise", v["top1_val"]),
                             ("te", "test_noise", board["top_k"][0]["test"]["score"])):  # fmt: skip
        labels = d["y_raw"][part]
        want = real(score, "balanced_accuracy", len(labels), labels)
        assert want > 1.5 * real(score, "balanced_accuracy", len(labels))
        assert v[key] >= want - 1e-4, part
    # a caller that has no labels (an older script) gets the former threshold
    monkeypatch.setattr(search, "sampling_noise", spy)
    refs = [{"name": "r", "va": {"score": 0.5}, "te": {"score": 0.5}}]
    top = {"val_mean": 0.9, "val_std": 0.0, "test": {"score": 0.9}}
    out = export.verdict(top, refs, 100, "classification", "balanced_accuracy")
    assert out["val_noise"] == pytest.approx(0.03) and seen == [("balanced_accuracy", None)] * 2


@pytest.mark.parametrize("budget", ["150ep", "260ep"])
def test_bug_129_the_same_command_gives_the_same_leaderboard(tmp_path, budget):
    """Was: the second run of the same `--budget 150ep` command gave another top-1: the trainings it
    reused were free, so later stages had more budget left."""
    csv = _hunt_csv(tmp_path / "a.csv", *_hunt_xy())
    a, b = (_hunt_design(csv, tmp_path / "o", budget=budget) for _ in range(2))
    rows = [
        [(r["name"], r["val_mean"], r["test"], r["n_runs"]) for r in x["top_k"]] for x in (a, b)
    ]
    assert rows[0] == rows[1] and a["verdict"] == b["verdict"]
    assert b["replay_info"]["cache_loaded"]
    assert a["budget"]["epochs_trained"] == b["budget"]["epochs_trained"]


def test_bug_129_a_reused_run_counts_once_and_only_on_an_epoch_budget(tmp_path):
    """The other side: a time budget still gets reused trainings for nothing, and a run made by this
    very command is not paid for twice."""
    from dlnet import clock

    d, cfg, path = _tab_data(), _cfg(), tmp_path / "c.json"
    clock.start("work")
    search.eval_runs(cfg, [d], build_model, 2, 2, 100, cache=search.RunCache(path), run_cost=2)
    assert clock.epochs() == 4
    clock.start("work")
    c = search.RunCache(path)
    for _ in range(2):
        assert len(search.eval_runs(cfg, [d], build_model, 2, 2, 100, cache=c, run_cost=2)[0]) == 2
    assert clock.epochs() == 4 and c.hits == 4
    clock.start("work")  # room for one run only: the second is left out, as it was without a cache
    c = search.RunCache(path)
    assert len(search.eval_runs(cfg, [d], build_model, 2, 2, 3, cache=c, run_cost=2)[0]) == 1
    clock.start("time")
    c = search.RunCache(path)
    assert len(search.eval_runs(cfg, [d], build_model, 2, 2, 0, cache=c, run_cost=2)[0]) == 2
    assert clock.epochs() == 0


def test_bug_130_the_no_data_value_of_float32_is_a_missing_value(tmp_path, capsys):
    """Was: -3.4028235e38 (the no-data value of raster files) in one test row ended in a traceback of
    scikit-learn: it is finite, but not after the division by the training deviation."""
    X, y = _hunt_xy()
    te = core.stratified_split(y.astype(np.float32), "regression", 0)[2]
    X[te[0], 2], X[te[1], 3] = -3.4028235e38, 1e30  # 1e30 is odd, but it is a number: it stays
    csv = _hunt_csv(tmp_path / "a.csv", X, y)
    Xf, yf, names = core.load_csv(csv, "y")
    assert np.isnan(Xf[te[0], 2]) and Xf[te[1], 3] == np.float32(1e30)
    assert "'c' has 1 infinite value(s)" in capsys.readouterr().out
    assert np.isnan(core.load_features(csv, names, "y")[te[0], 2])
    d = core.prepare(Xf, yf, "regression")
    assert all(np.isfinite(v).all() for v in d["Xnp"].values()) and "warnings" not in d


def test_bug_130_a_value_that_overflows_when_scaled_is_a_missing_value():
    """Was: the same traceback for any large value in a column of a small unit."""
    X, y = _hunt_xy()
    X[:, 2] *= 1e-9
    te = core.stratified_split(y.astype(np.float32), "regression", 0)[2]
    X[te[0], 2] = 1e35
    d = core.prepare(X, y, "regression")
    p = d["preprocess"]
    assert d["Xnp"]["te"][0, 2] == pytest.approx((p["median"][2] - p["mean"][2]) / p["std"][2])
    assert all(np.isfinite(v).all() for v in d["Xnp"].values())
    assert "1 value(s)" in d["warnings"][0] and "missing" in d["warnings"][0]


def test_bug_130_the_warning_reaches_the_leaderboard(tmp_path):
    """The table plugin wrote its own warnings over the ones of `prepare`."""
    X, y = _hunt_xy()
    X[:, 2] *= 1e-9
    X[core.stratified_split(y.astype(np.float32), "regression", 0)[2][0], 2] = 1e35
    csv = _hunt_csv(tmp_path / "a.csv", X, y)
    args = cli.build_parser().parse_args(["design", "--data", csv, "--target", "y"])
    from dlnet import plugins

    assert any("1 value(s)" in w for w in cli.prepare_data(plugins.route(csv), args)["warnings"])


def test_bug_131_an_advisor_that_repeats_a_design(tmp_path, monkeypatch, capsys):
    """Was: with --dse predictor a proposal that was trained before ended the design with LeakError;
    without it the same network was trained and listed again."""
    from dlnet import advisor, zoo

    calls = []

    def advise(cmd, card, context, objective, cands, *a, **kw):
        calls.append(kw.get("results"))
        old = [c for c in cands if c.get("spec")]
        new = {"op": "seq", "body": [{"op": "linear_act_norm", "out": 24}]}
        fresh = {**old[0], "spec": new, "family": "zoo_new", "origin": "ai_advisor"}
        return {"ranking": [0], "proposals": [dict(old[0]), fresh, dict(fresh)], "rationale": "",
                "dropped_ids": [], "invalid_proposals": 0}  # fmt: skip

    monkeypatch.setattr(advisor, "advise", advise)
    pools, real = [], search.run_search

    def spy(data, cands, *a, **kw):
        pools.append([zoo.signature(c["spec"]) for c in cands if c.get("spec")])
        return real(data, cands, *a, **kw)

    monkeypatch.setattr(search, "run_search", spy)
    csv = _hunt_csv(tmp_path / "a.csv", *_hunt_xy())
    board = _hunt_design(csv, tmp_path / "o", "--advisor-cmd", "x", "--dse", "predictor",
                         "--evolve", "1", budget="500ep", zoo="10")  # fmt: skip
    assert len(calls) == 2 and len(pools) == 2
    trained = pools[0] + pools[1]
    assert len(trained) == len(set(trained))
    ai = board["ai_advisor"]
    assert ai["seed_selection"]["proposals"] == 1 and ai["evolution"][0]["proposals"] == 0


@pytest.mark.parametrize("proposals, valid, invalid", [
    ({"op": "seq", "body": []}, 0, 1), ("a resnet", 0, 0), (7, 0, 0), (None, 0, 0), ([1, {}], 0, 2),
])  # fmt: skip
def test_bug_132_proposals_that_are_not_a_list(proposals, valid, invalid):
    """Was: `"proposals": {...}` instead of `[{...}]` ended the design with KeyError: slice."""
    from dlnet import advisor

    out = advisor.validate({"ranking": ["c0"], "proposals": proposals}, [{}], "vec", (5,), 1, "cls",
                           {}, 1e6, np.random.default_rng(0))  # fmt: skip
    assert out["ranking"] == [0]
    assert (len(out["proposals"]), out["invalid_proposals"]) == (valid, invalid)


def test_bug_132_one_valid_proposal_without_a_list_is_used():
    """The other side: the design the advisor meant is taken, with or without the brackets."""
    from dlnet import advisor
    from dlnet.zoo import space

    spec = space.population("vec", (5,), 1, 2, 0, 1e6)[0]["spec"]
    got = [advisor.validate({"proposals": p}, [], "vec", (5,), 1, "cls", {"lr": [1e-3]}, 1e6,
                            np.random.default_rng(0))["proposals"] for p in (spec, [spec])]  # fmt: skip
    assert len(got[0]) == 1 and got[0] == got[1]


def test_bug_133_parents_are_compared_after_the_same_epochs(tmp_path, monkeypatch):
    """Was: with Hyperband the children followed --rungs, so --rungs 12,36 drew the next parents from
    4-epoch and 12-epoch scores together."""
    from dlnet import design_run

    seen, breed = [], design_run._breed

    def spy(run, population, known, g):
        at = {id(c): run.trace["rung1_epochs"] for c, _ in run.trace["rung1"]}
        for ep, rows in run.trace.get("by_rung", []):
            for c, _, _ in rows:
                at.setdefault(id(c), ep)
        seen.append({at[id(c)] for c, _ in population})
        return breed(run, population, known, g)

    monkeypatch.setattr(design_run, "_breed", spy)
    csv = _hunt_csv(tmp_path / "a.csv", *_hunt_xy())
    _hunt_design(csv, tmp_path / "o", "--scheduler", "hyperband", "--rungs", "12,36", "--evolve", "2",
                 budget="900ep", zoo="10")  # fmt: skip
    assert seen == [{4}, {4}]


def test_bug_134_average_precision_of_equal_scores():
    """Was: average precision of a constant score was 1.0 when the anomalies come first."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(0)
    y = np.r_[np.ones(5), np.zeros(95)]
    for s in (np.ones(100), rng.integers(0, 4, 100), rng.normal(size=100)):
        for order in (slice(None), slice(None, None, -1)):
            got = core.anomaly_metrics(y[order], s[order])["average_precision"]
            assert got == pytest.approx(average_precision_score(y, s))


def test_bug_135_plan_and_cost_line_name_the_limit(tmp_path, capsys):
    """Was: `dlnet plan --max-params 10` blamed the data, and the log named only the other limits."""
    from dlnet import plan

    csv = _hunt_csv(tmp_path / "a.csv", *_hunt_xy())

    def make(*extra):
        argv = ["plan", "--data", csv, "--target", "y", "--budget", "100ep", "--per-family", "1",
                "--zoo", "0", *extra]  # fmt: skip
        return plan.make(cli.build_parser().parse_args(argv))["warnings"]

    (w,) = make("--max-params", "10")
    assert w["code"] == "no_candidate" and "none fits --max-params 10" in w["text"]
    table = json.loads((Path(plan.__file__).parent / "ui" / "i18n" / "en.json").read_text())
    shown = table["plan.warn.no_candidate"].format(**w["params"])  # the text of the dashboard
    assert "limits: --max-params 10)" in shown and w["params"]["n"] > 0
    out = capsys.readouterr()
    assert "over --max-params 10\n" in out.out + out.err
    assert not [w for w in make("--max-params", "10M") if w["code"] in ("no_candidate", "untimed")]


# ------------------------------------------------ the core parts of BUG-143, 144, 153 and 165
def test_bug_143_statistics_of_a_long_table_are_exact():
    """Was: the mean of a float32 table is a running float32 sum: std 104 instead of 100 for 200000
    rows of a pressure in Pa, 391 for a million."""
    rng = np.random.default_rng(0)
    X = (101_325 + 100 * rng.normal(size=(400_000, 2))).astype(np.float32)
    d = core.prepare(X, X[:, :2] * 2, "regression")
    tr = d["split"]["train"]
    mean, std = X[tr].astype(np.float64).mean(0), X[tr].astype(np.float64).std(0)
    p = d["preprocess"]
    assert np.allclose(p["std"], std, rtol=1e-4) and np.allclose(p["mean"], mean, atol=0.02)
    assert np.allclose(d["y_std"], 2 * std, rtol=1e-4) and np.allclose(
        d["y_mean"], 2 * mean, atol=0.04
    )
    for Z, axis in ((X, 0), (X, None), (X, (0, 1)), (X.T[:, :9], 1)):  # any axes, the type is kept
        for keep in (False, True):
            got = core.spread(Z, axis, keep)
            assert np.allclose(got, Z.astype(np.float64).std(axis, keepdims=keep), rtol=1e-4)
            assert got.dtype == Z.dtype and got.shape == Z.std(axis, keepdims=keep).shape
    # R2 sums over the rows too
    y = d["y_raw"]["tr"]
    m = core.compute_metrics(y, y + np.float32(100), "regression", "neg_rmse")
    assert m["r2"] == pytest.approx(1 - 100**2 / float(np.mean(4 * std**2)), abs=0.01)


def test_bug_144_the_metric_does_not_depend_on_the_class_code():
    """Was: a class that is not in training counted only when its code was not the last one."""
    X = np.random.default_rng(0).normal(size=(100, 4))
    last, middle = np.repeat([0, 1, 2], [60, 39, 1]), np.repeat([0, 2, 1], [60, 39, 1])
    got = [core.prepare(X, y, "classification")["primary"] for y in (last, middle)]
    assert got == ["balanced_accuracy"] * 2
    assert core.prepare(X[:99], last[:99], "classification")["primary"] == "accuracy"


@pytest.mark.parametrize(
    "metric", ["accuracy", "balanced_accuracy", "f1_macro", "auroc", "average_precision"]
)
def test_bug_153_the_profile_uses_the_noise_formula_of_the_ranking(metric):
    """Was: BUG-109 gave the ranking a formula for these metrics; the profile still said there is none."""
    import types

    from dlnet import problem_spec

    y = np.r_[np.ones(5, int), np.zeros(45, int)]
    y = np.stack([y, 1 - y], 1) if metric == "f1_macro" else y
    plugin = types.SimpleNamespace(split_unit="row", name="p")
    data = {"Xtr": y, "Xva": y, "Xte": y, "ytr": y, "yva": y, "yte": y, "y_raw": {"va": y}}
    prof = {"n_features": 3, "primary_metric": metric}
    noise = problem_spec.fields(plugin, data, prof)["noise_estimate"]
    assert noise["val_sampling_noise"] == round(search.sampling_noise(0.5, metric, 50, y), 5)
    assert ("class sizes" in noise["basis"]) == (metric != "accuracy")


def test_bug_165_a_resumed_fp16_run_equals_the_run_that_was_not_stopped(tmp_path, monkeypatch):
    """Was: last.pt did not hold the state of the loss scaler, so a resumed fp16 run started again at
    scale 65536, skipped steps and ended with other weights."""
    import contextlib

    X = np.random.default_rng(0).normal(size=(120, 5)).astype("float32")
    y = X[:, 0] * 3 + X[:, 1]
    y[::17] *= 30  # a few large errors: the first scale overflows
    data = core.prepare(X, y, "regression", seed=0)
    real = core.Trainer.fit

    def run(folder, resume=False, stop_after=None):
        monkeypatch.setenv("DLNET_TRACK", str(folder))
        monkeypatch.setenv("DLNET_CKPT_EVERY", "1")
        monkeypatch.setenv("DLNET_RESUME", "1" if resume else "0")
        torch.manual_seed(5)
        model, calls = build_model(_cfg(width=8), 5, 1), []

        def fit(self, *a, **k):
            if len(calls) == stop_after:
                raise KeyboardInterrupt
            calls.append(1)
            return real(self, *a, **k)

        monkeypatch.setattr(core.Trainer, "fit", fit)
        with contextlib.suppress(KeyboardInterrupt):
            tr, _ = core.train_full(model, data, 3e-3, 1e-4, 4, 6, seed=5, device="cpu", amp="fp16")
            return [h["train_loss"] for h in tr.history]

    whole = run(tmp_path / "whole")
    run(tmp_path / "cut", stop_after=3)
    old = torch.load(tmp_path / "cut" / "last.pt", weights_only=True)
    assert run(tmp_path / "cut", resume=True) == whole
    # a checkpoint of an older version has no scaler: it still resumes
    old.pop("scaler")
    torch.save(old, tmp_path / "cut" / "last.pt")
    assert len(run(tmp_path / "cut", resume=True)) == 6


# --------------------------- BUG-279..293: exported packages, inference, the design pipeline


def _acts_export(out, acts=("selu", "mish"), widths=(64, 64)):
    """Packages of RealMLP networks for the data of `_tab_data`: (folders top1, top2)."""
    from dlnet import zoo
    from dlnet.zoo import families

    data = _tab_data()
    cands = []
    for act, width in zip(acts, widths, strict=True):
        c = {"family": "realmlp", "width": width, "depth": 2, "dropout": 0.0, "act": act,
             "lr": 1e-2, "wd": 1e-4, "batch": 32}  # fmt: skip
        families.complete(c, "tabular", (4,), 2)
        cands.append({**c, "params": families.count_params(c)})
    res = search.run_search(data, cands, time.time() + 600, len(acts), zoo.build_model, rungs=(1,),
                            seeds=1, log=lambda *_: None)  # fmt: skip
    ref = [{"name": "m", "seconds": 0, "va": {"score": 0.5},
            "te": {"score": 0.5, "accuracy": 0.5, "balanced_accuracy": 0.5}}]  # fmt: skip
    chosen = search.select_topk(res, len(acts))
    export.export(out, plugins.get_plugin("tabular"), data, {"n_features": 4}, chosen, ref, 0)
    return sorted(p for p in out.glob("top[0-9]_realmlp"))


def _random_weights(pkg):
    """model.pt and preprocess.json as train.py leaves them; returns the package's own network."""
    from dlnet import standalone

    cfg = json.loads((pkg / "config.yaml").read_text())
    torch.manual_seed(7)
    model = standalone.load((pkg / "model.py").read_text()).build_model().eval()
    torch.save(model.state_dict(), pkg / "model.pt")
    (pkg / "preprocess.json").write_text(json.dumps({"task": cfg["task"], "classes": [0, 1]}))
    return model


@pytest.mark.regression
@pytest.mark.parametrize("widths", [(64, 64), (64, 128)])
def test_bug_279_every_package_loads_its_own_network(tmp_path, monkeypatch, widths):
    """Was: inference.load(top2) after inference.load(top1) took the network of top1 from
    sys.modules["model"]: other predictions without a word when the weights had the same shapes, an
    error when not; a file model.py in the current folder was taken for the network too."""
    from dlnet import inference

    pkgs = _acts_export(tmp_path / "o", widths=widths)
    own = [_random_weights(p) for p in pkgs]
    x = torch.randn(16, 4)
    monkeypatch.delitem(sys.modules, "model", raising=False)
    (tmp_path / "model.py").write_text("raise RuntimeError('a file of the user')\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", ["", *sys.path])
    loaded = [inference.load(p.relative_to(tmp_path))[0] for p in pkgs]
    for mine, theirs in zip(loaded, own, strict=True):
        torch.testing.assert_close(mine(x), theirs(x), rtol=0, atol=0)
    assert not torch.equal(loaded[0](x), loaded[1](x))
    assert sys.path[0] == "" and sys.path.count(str(pkgs[1])) == 1  # its helper files are found
    inference.load(pkgs[1])
    assert sys.path.count(str(pkgs[1])) == 1 and "model" not in sys.modules


@pytest.mark.regression
def test_bug_279_packages_with_a_zoo_folder_load_their_own_zoo(tmp_path, monkeypatch):
    """The layout with zoo/ next to model.py: each package builds from its own zoo/, in a Python
    without DLNet."""
    import shutil
    import subprocess

    from dlnet import inference, manifest

    pkgs = []
    for name, value in (("a", 1.0), ("b", 2.0)):
        p = tmp_path / name
        (p / "zoo").mkdir(parents=True)
        shutil.copy(inference.__file__, p / "inference.py")
        (p / "model.py").write_text("from zoo import build_model\n")
        (p / "zoo" / "__init__.py").write_text("from .net import build_model\n")
        (p / "zoo" / "net.py").write_text(
            "import torch\nclass Net(torch.nn.Module):\n"
            f"    def forward(self, x):\n        return x * {value}\n"
            "def build_model(arch, i, o):\n    return Net()\n"
        )
        (p / "config.yaml").write_text('{"arch": {}, "in_dim": 1, "out_dim": 1}')
        (p / "preprocess.json").write_text("{}")
        torch.save({}, p / "model.pt")
        manifest.seal(p)
        pkgs.append(p)
    code = (
        "import sys, torch; sys.path.insert(0, sys.argv[1]); import inference\n"
        "a, b = (inference.load(p)[0] for p in sys.argv[1:])\n"
        "print(a(torch.ones(1)).item(), b(torch.ones(1)).item(), 'dlnet' in sys.modules)"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code, *map(str, pkgs)], capture_output=True, text=True,
                       cwd=tmp_path, env=env, timeout=120, check=False)  # fmt: skip
    assert r.stdout.split() == ["1.0", "2.0", "False"], r.stderr[-800:]
    monkeypatch.setattr(sys, "path", list(sys.path))
    # in this Python: the zoo a user has imported already is there again afterwards
    monkeypatch.setitem(sys.modules, "zoo", json)
    assert [inference.load(p)[0](torch.ones(1)).item() for p in pkgs] == [1.0, 2.0]
    assert sys.modules["zoo"] is json and "zoo.net" not in sys.modules


@pytest.mark.regression
def test_bug_280_a_new_run_keeps_what_dlnet_did_not_write(tmp_path, capsys):
    """Was: the next run into the same --out deleted every file and folder named top<digit>*_* and
    everything inside reference/."""
    out = tmp_path / "o"
    _export_minimal(out)
    pkg = next(out.glob("top1_*"))
    mine = {"top10_genes.csv": "a", "top1_my_analysis/notes.txt": "b", "notes.txt": "c",
            "top9_plot/x.png": "d", "reference/paper.pdf": "e"}  # fmt: skip
    for name, text in mine.items():
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_text(text)
    (pkg / "model.pt").write_bytes(b"old weights")  # written by its train.py: part of the old run
    capsys.readouterr()
    _export_minimal(out)
    said = capsys.readouterr().err
    kept = {n.replace("reference/", "kept_reference/"): text for n, text in mine.items()}
    assert {n: (out / n).read_text() for n in kept} == kept
    assert "top10_genes.csv" in said and "top1_my_analysis" in said and "kept_reference" in said
    assert not (pkg / "model.pt").exists() and (out / "reference" / "results.json").exists()
    assert sorted(p.name for p in out.glob("kept_*")) == ["kept_reference"]


@pytest.mark.regression
@pytest.mark.parametrize("change", ["file", "code", "unsealed"])
def test_bug_280_a_changed_package_is_renamed_not_deleted(tmp_path, capsys, change):
    """A package with a file of the user, or with code somebody changed, is not proven to be DLNet's."""
    from dlnet import manifest

    out = tmp_path / "o"
    for i in range(2):
        _export_minimal(out)
        pkg = next(out.glob("top1_*"))
        if change == "file":
            (pkg / "my_notes.md").write_text(f"mine {i}")
        elif change == "code":
            (pkg / "train.py").write_text(f"# mine {i}")
        else:
            (pkg / manifest.NAME).unlink()
    capsys.readouterr()
    _export_minimal(out)
    assert f"kept_{pkg.name}_2" in capsys.readouterr().err
    old = [out / f"kept_{pkg.name}", out / f"kept_{pkg.name}_2"]
    assert all((p / "config.yaml").exists() for p in old)
    if change != "unsealed":
        name = {"file": "my_notes.md", "code": "train.py"}[change]
        assert [(p / name).read_text()[-6:] for p in old] == ["mine 0", "mine 1"]
    assert manifest.problems(pkg) == []


@pytest.mark.regression
def test_bug_280_an_interrupted_swap_is_cleaned_by_the_next_run(tmp_path, monkeypatch, capsys):
    """The names of the packages survive in the marker of a swap that broke off; a folder of the user
    that has the name of a new package is renamed."""
    out = tmp_path / "o"
    _export_minimal(out)
    pkg = next(out.glob("top1_*"))
    real = Path.replace

    def broken(self, target):
        if self.name == "leaderboard.json":
            raise KeyboardInterrupt
        return real(self, target)

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(KeyboardInterrupt):
        _export_minimal(out)
    monkeypatch.undo()
    assert not (out / "leaderboard.json").exists() and pkg.is_dir()
    _export_minimal(out)
    assert not list(out.glob("kept_*")) and (out / "leaderboard.json").exists()
    # a board that does not name the package (damaged, or edited): the folder is not proven ours
    (out / "leaderboard.json").write_text('{"top_k": [{"name": "../x"}, {"name": 3}, 5]}')
    capsys.readouterr()
    _export_minimal(out)
    assert (out / f"kept_{pkg.name}" / "config.yaml").exists() and pkg.is_dir()
    (out / "leaderboard.json").write_text("[broken")
    _export_minimal(out)
    assert (out / f"kept_{pkg.name}_2").is_dir()


@pytest.mark.regression
def test_bug_281_seeds_with_a_proxy_stage_that_ran_out_of_time(tmp_path, monkeypatch):
    """Was: KeyError in _select_seeds when the proxy stage stopped after exactly --seeds candidates and
    the selection kept others."""
    from dlnet import design_run

    def first_three(run):
        for c in run.cands[:3]:
            run.zc[id(c)] = {"synflow": 1.0, "params": float(c["params"])}

    monkeypatch.setattr(design_run, "_score_proxies", first_three)
    X, y = _tab_xy(160, 0)
    rows = [",".join(f"{v:.5f}" for v in r) + f",{k}" for r, k in zip(X, y, strict=True)]
    (tmp_path / "t.csv").write_text("a,b,c,d,y\n" + "\n".join(rows))
    argv = ["design", "--data", str(tmp_path / "t.csv"), "--target", "y", "--out", str(tmp_path / "o"),
            "--budget", "30ep", "--seeds", "3", "--seed-order", "random", "--topk", "1", "--zoo", "2",
            "--per-family", "1", "--evolve", "0", "--threads", "1", "--no-builtin-meta"]  # fmt: skip
    assert cli.main(argv) == 0


@pytest.mark.regression
@pytest.mark.parametrize("rows", [1, 2])
def test_bug_282_the_exported_graph_takes_any_number_of_samples(tmp_path, rows):
    """Was: model.pt2 accepted only as many samples as the example input had (2, or 1)."""
    from dlnet import inference

    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 2)).eval()  # fmt: skip
    inference.export(m, torch.randn(rows, 4), tmp_path / "m.pt2")
    graph = torch.export.load(str(tmp_path / "m.pt2")).module()
    for n in (1, 2, 5):
        x = torch.randn(n, 4)
        torch.testing.assert_close(graph(x), m(x))


@pytest.mark.regression
def test_bug_282_a_network_that_needs_a_fixed_batch_is_still_exported_and_says_so(tmp_path, capsys, monkeypatch):  # fmt: skip
    from dlnet import inference

    m, x = torch.nn.Linear(4, 2).eval(), torch.randn(3, 4)
    real = torch.export.export

    def fixed_only(model, args, dynamic_shapes=None):
        if dynamic_shapes:
            raise RuntimeError("the batch dimension was specialised")
        return real(model, args)

    monkeypatch.setattr(torch.export, "export", fixed_only)
    inference.export(m, x, tmp_path / "m.pt2")
    assert "exactly 3 sample(s)" in capsys.readouterr().out
    graph = torch.export.load(str(tmp_path / "m.pt2")).module()
    torch.testing.assert_close(graph(x), m(x))


@pytest.mark.regression
def test_bug_283_standalone_keeps_the_package_runnable(tmp_path, capsys):
    """Was: `dlnet standalone PKG` rewrote model.py and removed zoo/ but left the old manifest: trials,
    sweeps, dlnet_train and dlnet_predict refused the package."""
    import shutil

    from dlnet import manifest, standalone

    pkg = _acts_export(tmp_path / "o", ("selu",), (64,))[0]
    src = Path(standalone.__file__).parent

    def old_layout(seal=True):
        shutil.copy(src / "zoo_model.py", pkg / "model.py")
        shutil.copytree(src / "zoo", pkg / "zoo", ignore=shutil.ignore_patterns("__pycache__"))
        if seal:
            manifest.seal(pkg)

    old_layout()
    assert cli.main(["standalone", str(pkg)]) == 0 and manifest.problems(pkg) == []
    # code somebody changed stays reported: the command does not vouch for it
    old_layout()
    (pkg / "train.py").write_text("# changed\n")
    assert cli.main(["standalone", str(pkg)]) == 0
    assert "train.py was modified" in manifest.problems(pkg)
    assert "not sealed again" in capsys.readouterr().out
    # a package older than the manifests gets none by itself
    old_layout(seal=False)
    (pkg / manifest.NAME).unlink()
    assert cli.main(["standalone", str(pkg)]) == 0 and not (pkg / manifest.NAME).exists()


def _gan_file(path, shape=(40, 8, 8)):
    np.savez(path, X=np.random.default_rng(0).normal(size=shape).astype("float32"))
    return str(path)


def _unfold_file(path):
    r = np.random.default_rng(0)
    A = r.normal(size=(20, 40)) / 20**0.5
    X = r.normal(size=(300, 40)) * (r.random((300, 40)) < 0.1)
    np.savez(path, A=A, X=X, Y=X @ A.T + 0.01 * r.normal(size=(300, 20)))
    return str(path)


def _small_run(tmp_path, command, *more):
    """argv of a short `gan` / `unfold` run into tmp_path/o."""
    data = (_gan_file if command == "gan" else _unfold_file)(tmp_path / "d.npz")
    size = ["--candidates", "2"] if command == "gan" else ["--layers", "2,3"]
    return [command, "--data", data, "--out", str(tmp_path / "o"), "--epochs", "1", "--seeds", "1",
            "--topk", "2", *size, *more]  # fmt: skip


@pytest.mark.regression
@pytest.mark.parametrize("command", ["gan", "unfold"])
def test_bug_285_a_failed_write_keeps_the_old_result(tmp_path, monkeypatch, capsys, command):
    """Was: gan and unfold deleted the old result first and wrote straight into --out; a full disk
    left half a folder that the next run refused as "not a DLNet output"."""
    import errno
    import shutil

    argv, out = _small_run(tmp_path, command), tmp_path / "o"
    assert cli.main(argv) == 0
    before = (out / "leaderboard.json").read_text()
    names = sorted(p.name for p in out.iterdir())
    (out / "top1_mine").mkdir()

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copy", full)
    with pytest.raises(CliError, match=r"cannot write .*[/\\]o: No space left") as e:
        cli.main(argv)
    monkeypatch.undo()
    assert e.value.error_id == "E-DISK-WRITE"
    assert (out / "leaderboard.json").read_text() == before
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "top1_mine"])
    assert cli.main([*argv, "--topk", "1"]) == 0  # the packages of the last run are replaced
    left = sorted(p.name for p in out.glob("*top*_*"))
    assert len(left) == 2 and "top1_mine" in left, left


@pytest.mark.regression
def test_bug_287_gan_refuses_images_that_are_not_square(tmp_path):
    """Was: a RuntimeError traceback of torch.cat in mmd2 after the first training."""
    argv = _small_run(tmp_path, "gan")
    _gan_file(tmp_path / "d.npz", (40, 16, 8))
    with pytest.raises(CliError, match=r"16 x 8.*square") as e:
        cli.main(argv)
    assert e.value.error_id == "E-GAN-SIZE" and not (tmp_path / "o").exists()
    _gan_file(tmp_path / "d.npz", (40, 1, 16, 16))  # square, but in the order of PyTorch
    with pytest.raises(CliError, match=r"save X.transpose\(0, 2, 3, 1\)"):
        cli.main(argv)
    _gan_file(tmp_path / "d.npz", (40, 16, 16, 1))
    assert cli.main(argv) == 0


@pytest.mark.regression
def test_bug_288_gan_and_unfold_packages_run_from_any_folder(tmp_path):
    """Was: train.py and sample.py opened config.yaml of the current folder, and the tests of a GAN
    package did not find `model` (BUG-027 fixed the other packages)."""
    import subprocess

    away = tmp_path / "elsewhere"
    away.mkdir()

    def run(*args):
        return subprocess.run([sys.executable, *map(str, args)], cwd=away, capture_output=True,
                              text=True, timeout=300, check=False)  # fmt: skip

    pkgs, rc = {}, {}
    for command, script in (("gan", "sample.py"), ("unfold", None)):
        work = tmp_path / command
        work.mkdir()
        argv = _small_run(work, command)
        assert cli.main(argv) == 0
        pkg = pkgs[command] = next((work / "o").glob("top1_*"))
        rc[command, "tests"] = run("-m", "pytest", "-q", "-p", "no:cacheprovider", pkg / "tests")
        rc[command, "train"] = run(pkg / "train.py", "--data", argv[2], "--epochs", "1")
        if script:
            rc[command, script] = run(pkg / script, "--n", "3")
    assert {k: r.stderr[-300:] for k, r in rc.items() if r.returncode} == {}
    assert [p.name for p in away.iterdir()] == ["samples.npy"]  # weights go into the package
    assert len(np.load(away / "samples.npy")) == 3


@pytest.mark.regression
def test_bug_289_no_win_is_declared_from_one_seed(tmp_path, monkeypatch):
    """Was: the spread of one seed is 0, so any margin was a win in `unfold` and `gan`."""
    from dlnet import gan_run, unfold

    # networks far better than the classical solvers (-30 dB against -1 dB)
    monkeypatch.setattr(unfold.LISTA, "forward", lambda self, y: None)
    monkeypatch.setattr(unfold, "nmse_db", lambda pred, x: -30.0 if pred is None else -1.0)
    monkeypatch.setattr(unfold, "train_lista", lambda *a, **k: -30.0)
    for command, row_key, key in (("unfold", "beats_iterative", "beats_iterative_at_every_K"),
                                  ("gan", None, "beats_gaussian_fit")):  # fmt: skip
        work = tmp_path / command
        work.mkdir()
        for seeds, wins in (("1", False), ("2", True)):
            if command == "gan":
                monkeypatch.setattr(gan_run, "mmd2", _scripted_mmd(int(seeds)))
            assert cli.main(_small_run(work, command, "--seeds", seeds)) == 0
            board = json.loads((work / "o" / "leaderboard.json").read_text())
            assert board["verdict"][key] is wins and board["verdict"]["single_seed"] is (not wins)
            assert board["verdict"]["indicative_win"] is (not wins)
            if row_key:
                assert {r[row_key] for r in board["top_k"]} == {wins}
            md = (work / "o" / "leaderboard.md").read_text()
            assert ("indicative, single seed" in md) is (not wins)


def _scripted_mmd(seeds, candidates=2):
    """mmd2 that gives every generator 0.1 and then the two baselines 1.0."""
    calls = iter([0.1] * (seeds * candidates) + [1.0, 1.0])
    return lambda x, y: next(calls)


@pytest.mark.regression
def test_bug_291_wrong_option_values_end_in_one_line_before_the_data_is_read(tmp_path):
    """Was: tracebacks for --target-cost abc, --extra-specs with broken JSON or no list, and --out that
    is a file; the first three only after the reference and proxy stages."""
    files = {"broken.json": '[{"op": "seq"', "dict.json": '{"op": "seq", "body": []}',
             "numbers.json": "[1, 2]", "a_file": "x", "empty.csv": "a,y\n"}  # fmt: skip
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    base = ["design", "--data", str(tmp_path / "empty.csv"), "--target", "y"]
    out = ["--out", str(tmp_path / "o")]
    for extra, said in (
        ([*out, "--objective", "balanced", "--target-cost", "abc"], "bad --target-cost 'abc'"),
        ([*out, "--extra-specs", str(tmp_path / "broken.json")], "broken.json: not valid JSON"),
        ([*out, "--extra-specs", str(tmp_path / "dict.json")], "a JSON list of zoo specs"),
        ([*out, "--extra-specs", str(tmp_path / "numbers.json")], "a JSON list of zoo specs"),
        (["--out", str(tmp_path / "a_file")], "a_file is a file"),
    ):
        with pytest.raises(CliError, match=re.escape(said)) as e:
            cli.main([*base, *extra])
        assert e.value.error_id == "E-OPTION-VALUE"
    for command in ("gan", "unfold"):
        with pytest.raises(CliError, match="a_file is a file"):
            cli.main([command, "--data", "x.npz", "--out", str(tmp_path / "a_file")])


@pytest.mark.regression
def test_bug_291_a_list_of_specs_is_still_added(tmp_path, capsys):
    X, y = _tab_xy(160, 0)
    rows = [",".join(f"{v:.5f}" for v in r) + f",{k}" for r, k in zip(X, y, strict=True)]
    (tmp_path / "t.csv").write_text("a,b,c,d,y\n" + "\n".join(rows))
    spec = {"op": "seq", "body": [{"op": "mlp_block", "out": 32}]}
    (tmp_path / "s.json").write_text(json.dumps([spec]))
    argv = ["design", "--data", str(tmp_path / "t.csv"), "--target", "y", "--out", str(tmp_path / "o"),
            "--budget", "20ep", "--extra-specs", str(tmp_path / "s.json"), "--topk", "1", "--zoo", "0",
            "--per-family", "1", "--evolve", "0", "--threads", "1", "--no-proxies", "--no-builtin-meta",
            "--objective", "balanced", "--target-cost", "2k"]  # fmt: skip
    assert cli.main(argv) == 0
    assert re.search(r"\[extra\] \d valid architectures", capsys.readouterr().err)


@pytest.mark.regression
@pytest.mark.parametrize(
    ("val", "test", "warns"),
    [
        ({"rmse": 233.7, "score": -233.7}, {"rmse": 234.1, "score": -234.1}, False),
        ({"rmse": 0.010, "score": -0.010}, {"rmse": 0.019, "score": -0.019}, True),
        ({"psnr": 40.0, "score": 40.0}, {"psnr": 39.8, "score": 39.8}, False),
        ({"mse": 1.0, "score": -1.0}, {"mse": 2.0, "score": -2.0}, True),
        ({"accuracy": 0.90, "score": 0.90}, {"accuracy": 0.87, "score": 0.87}, False),
        ({"accuracy": 0.90, "score": 0.90}, {"accuracy": 0.80, "score": 0.80}, True),
    ],
)
def test_bug_292_the_trial_report_judges_a_gap_in_the_unit_of_the_metric(val, test, warns):
    """Was: RMSE 233.7 against 234.1 "differ by more than 0.05: the split is small or the model is
    tuned to the validation split"; an RMSE of 0.010 against 0.019 was not mentioned."""
    from dlnet import report

    t = {"status": "succeeded", "hparams": {"epochs": 1}, "final": {"val": val, "test": test}}
    obs = report.observations(t, [{"epoch": 1, "train_loss": 1.0, "val": val["score"]}], None)
    assert any("tuned to the validation split" in o for o in obs) is warns


@pytest.mark.regression
def test_bug_293_the_steps_of_a_diffusion_package_are_checked(monkeypatch):
    """Was: predict.py --steps 0 sampled with the designed number without a word; -1 and 5000 ended in
    a traceback."""
    from dlnet import diffusion, inference

    monkeypatch.setitem(sys.modules, "diffusion", diffusion)
    meta = {"diffusion": {"steps": 5, "timesteps": 1000}}
    for steps in (0, -1, 1001):
        with pytest.raises(SystemExit, match=rf"--steps {steps}: .* 1 to 1000"):
            inference.diffusion_steps(meta, steps)
    assert [inference.diffusion_steps(meta, s) for s in (None, 1, 1000)] == [5, 1, 1000]


def _fusion_argv(tmp_path, *more):
    yy, xx = np.mgrid[:64, :64]
    cube = np.stack([0.5 + 0.4 * np.sin(xx / (5 + b)) * np.cos(yy / 7) for b in range(8)], -1)
    np.save(tmp_path / "c.npy", cube.astype("float32"))
    return ["design", "--data", str(tmp_path / "c.npy"), "--plugin", "hsi_sr", "--task", "fusion",
            "--sr-patch", "8", "--out", str(tmp_path / "o"), "--budget", "6ep", "--no-proxies",
            "--topk", "1", "--per-family", "1", "--evolve", "0", "--threads", "1", *more]  # fmt: skip


@pytest.mark.regression
def test_bug_284_the_size_limits_hold_for_fusion(tmp_path):
    """Was: --max-params / --max-flops / --max-vram and --extra-specs were ignored without a word for
    --task fusion, and the leaderboard had no FLOPs."""
    for limit in (["--max-params", "100"], ["--max-flops", "10"], ["--max-vram", "0.0001"]):
        with pytest.raises(CliError, match=f"none fits {limit[0]}") as e:
            cli.main(_fusion_argv(tmp_path, *limit))
        assert e.value.error_id == "E-NO-CANDIDATE-LIMITS"
    (tmp_path / "s.json").write_text('[{"op": "seq", "body": []}]')
    with pytest.raises(CliError, match="--task fusion"):
        cli.main(_fusion_argv(tmp_path, "--extra-specs", str(tmp_path / "s.json")))
    assert cli.main(_fusion_argv(tmp_path, "--max-params", "1M", "--max-flops", "10G")) == 0
    row = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"][0]
    assert 0 < row["params"] <= 1e6 and 0 < row["flops"] <= 1e10 and row["vram_mb"] > 0


@pytest.mark.regression
def test_bug_286_a_npy_cube_is_read_whatever_the_training_array_was_called(tmp_path, monkeypatch):
    """Was: a package trained with --cube-key a refused `predict.py --data cube.npy` ("array 'a' not
    found (has ['array'])"), the command of the user guide."""
    from dlnet import hsi_sr_data, inference

    monkeypatch.setitem(sys.modules, "hsi_sr_data", hsi_sr_data)
    monkeypatch.setitem(sys.modules, "hsi_data", hsi_data)
    cube = np.random.default_rng(0).random((16, 16, 4)).astype("float32")
    sr = hsi_sr_data.build(np.repeat(np.repeat(cube, 2, 0), 2, 1)[None], scale=2, patch=8)
    hsi = {"type": "hsi", "patch": 3, "mean": [0.0] * 4, "std": [1.0] * 4, "scale": [1.0] * 4,
           "components": np.eye(4).tolist()}  # fmt: skip
    np.save(tmp_path / "x.npy", cube)
    np.savez(tmp_path / "x.npz", a=cube, b=cube)
    cfg = {"data": {"cube_key": "a"}}
    for pre in (sr["preprocess"], hsi):
        for name in ("x.npy", "x.npz"):
            assert len(inference.prepare_input({"preprocess": pre}, cfg, str(tmp_path / name))) > 0
        with pytest.raises(SystemExit, match="'c'"):  # a named array that is not there
            inference.prepare_input({"preprocess": pre}, {"data": {"cube_key": "c"}}, str(tmp_path / "x.npz"))  # fmt: skip


@pytest.mark.regression
def test_bug_290_a_time_ordered_split_is_counted_once(tmp_path, capsys):
    """Was: --cv-splits 2 on a series made the same split twice, called it "2 different splits" and
    refused the verdict because "some test rows were used" (none were)."""
    import argparse

    from dlnet import design_run

    np.savez(tmp_path / "s.npz", series=np.sin(np.arange(600) / 7).astype("float32"))
    args = argparse.Namespace(
        data=str(tmp_path / "s.npz"), seed=0, x_key=None, lookback=16, horizon=4
    )
    plugin = plugins.get_plugin("forecasting")
    data = plugin.prepare(args)
    folds, optimistic = design_run._build_folds(plugin, args, data, 3)
    assert len(folds) == 1 and optimistic is False
    assert any("--cv-splits 3 was not used" in w for w in data["warnings"])
    assert capsys.readouterr().err.count("was not used") == 1


@pytest.mark.regression
def test_bug_282_onnx_gets_the_graph_for_any_number_of_samples(tmp_path, monkeypatch):
    """Was: the .onnx file was fixed to the number of samples of the example input too."""
    from dlnet import inference

    m, seen = torch.nn.Linear(4, 2).eval(), []
    monkeypatch.setattr(torch.onnx, "export", lambda prog, args, path, dynamo: seen.append(prog))
    inference.export(m, torch.randn(2, 4), tmp_path / "m.onnx")
    torch.testing.assert_close(seen[0].module()(torch.ones(5, 4)), m(torch.ones(5, 4)))


def _shared_cfg(kind="vec", dims=(8,)):
    """A graph whose layer `a` is used three times, once inside a nested shared block."""
    inner = {"op": "seq", "body": [{"op": "linear", "out": 8, "bias": True}, {"op": "act", "act": "gelu"}]}  # fmt: skip
    spec = {"op": "graph", "nodes": [
        {"id": "a", **inner},
        {"id": "b", "from": "a", "share": "a", **inner},
        {"id": "c", "from": "b", "share": "a", **inner},
        {"id": "d", "from": "c", "op": "linear", "out": 8, "bias": True},
    ], "out": "d"}  # fmt: skip
    return {"spec": spec, "input": {"kind": kind, "dims": list(dims)}, "head": "cls", "out_dim": 3,
            "dropout": 0.0}  # fmt: skip


@pytest.mark.regression
def test_bug_319_a_shared_layer_stays_one_layer_in_the_standalone_source():
    """Was: a module used by several graph nodes (`share`) was written once per use, so its weights were
    no longer tied; the check refused the network ("trains other parameters")."""
    from dlnet import standalone, zoo

    cfg = _shared_cfg()
    text, _ = standalone.verified_source(cfg)
    net, ref = standalone.load(text).build_model(), zoo.build_model(cfg)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(net) == count(ref) and text.count("shared_1 = ") == 1
    net.load_state_dict(ref.state_dict())
    x = torch.randn(6, 8)
    torch.testing.assert_close(net(x), ref(x))
    for m in (net, ref):
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        m(x).square().sum().backward()
        opt.step()
    torch.testing.assert_close(net(x), ref(x))  # trained the same way
    tied = [v for k, v in net.state_dict().items() if k.endswith("weight") and v.shape == (8, 8)]
    assert len(tied) == 4 and sum(torch.equal(tied[0], t) for t in tied) == 3


@pytest.mark.regression
def test_bug_319_the_spread_of_a_few_first_weights_is_not_judged_by_a_factor_of_two():
    """Was: two draws of a bias with 3 values often differ by more than a factor 2 in their spread, and
    the standalone source of such a network was refused by chance."""
    from dlnet import standalone

    rng = np.random.default_rng(0)
    for n in (3, 5, 20):
        a, b = (rng.normal(size=(20000, n)).std(1, ddof=1) for _ in range(2))
        limit = standalone._spread_limit(n)
        assert ((a / b < limit) & (b / a < limit)).mean() > 0.9998
    assert standalone._spread_limit(3) == pytest.approx(
        1000, rel=0.01
    )  # F(2, 2): sf(x) = 1 / (1 + x)
    assert standalone._spread_limit(1000) == 2.0  # many values: as before


# --------------------------- BUG-256..273: dashboard, chat and editor (2.19.2)

import contextlib as _ctx
import signal as _signal
import subprocess as _subprocess

import test_ide as _test_ide

from dlnet import cli_schema as _schema
from dlnet import ide as _ide
from dlnet import start_flow as _start_flow
from dlnet import ui_app as _ui_app
from dlnet import ui_state as _ui_state
from dlnet.chat import permissions as _perm
from dlnet.chat import runner as _runner
from dlnet.chat import usage as _usage
from dlnet.chat.store import ChatStore as _ChatStore


def _js(name, start="", end=""):
    """The source of a dashboard module, or the part of it from `start` up to `end`."""
    src = (_test_ui.UI / "js" / name).read_text(encoding="utf-8")
    src = src[src.index(start) :]
    return src[: src.index(end, len(start))] if end else src


def _both(first, second):
    """Run two functions at the same time; the results and the errors."""
    done, errors = [], []

    def call(fn):
        try:
            done.append(fn())
        except Exception as exc:  # noqa: BLE001 - the test looks at it
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(fn,)) for fn in (first, second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return done, errors


@pytest.fixture
def state_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    return tmp_path


def _agent(fake_bins, name, body):
    exe = fake_bins.dir / name
    exe.write_text(f"#!{sys.executable}\nimport json, os, subprocess, sys, time\n{body}")
    exe.chmod(0o755)


def test_bug_256_a_dialog_opened_from_a_dialog_gives_the_first_one_back():
    """Was: Browse in the Open example dialog wiped the form, and its key handler stayed and
    swallowed every Tab of the dashboard."""
    dialog = _js("components.js", "const OPEN = [];", "/** Runs a tool")
    # the dialogs are a stack: the page shows the last one, and a close shows the one below
    assert "m.replaceChildren(...(top ? [top.box] : []))" in dialog and "m.hidden = !top" in dialog
    assert "OPEN.push(me)" in dialog and dialog.count("showTop();") == 2
    close = dialog[dialog.index("const close = ") : dialog.index("const keys = ")]
    for step in ("OPEN.splice(at, 1)", 'removeEventListener("keydown", keys, true)', "showTop()"):
        assert step in close
    keys = dialog[dialog.index("const keys = ") : dialog.index("const me = ")]
    assert keys.index("!== me) return;") < keys.index('"Escape"') < keys.index('"Tab"')
    assert "m.replaceChildren(box)" not in dialog and "m.replaceChildren()" not in dialog
    # the folder that was picked is also in the command the dialog shows
    assert "dest.value = p; showCmd();" in _js("pages/examples.js")


def test_bug_257_colab_starts_only_after_the_person_saw_the_upload(ui):
    """Was: a training or a sweep on Colab said "started" and started nothing: the server had asked
    for a confirmation that the page did not show."""
    srv, port = ui
    ws = srv.app.ws.root
    (ws / "data" / "x.csv").write_text("a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    pkg = ws / "runs" / "r1" / "top1_mlp"
    pkg.mkdir(parents=True)
    for name, text in (
        ("train.py", "print(1)\n"),
        ("model.py", "x = 1\n"),
        ("config.yaml", "a: 1\n"),
    ):
        (pkg / name).write_text(text)
    base = {"data": "data/x.csv", "target": "y", "gpu": "T4"}
    package = "runs/r1/top1_mlp"
    for tool, args in (
        ("dlnet_train", {**base, "package": package, "backend": "colab"}),
        (
            "dlnet_sweep",
            {
                **base,
                "action": "start",
                "packages": [package],
                "backends": ["colab"],
                "space": "lr=0.001",
            },
        ),
    ):
        st, b = _ui_post(srv, port, f"/api/tool/{tool}", args)
        assert "result" in b, b
        r = b["result"]
        assert st == 200 and r["status"] == "confirmation_required" and r["started"] is False
        assert r["uploads"] == "data/x.csv" and {"trials", "hours_each", "units", "balance"} <= set(
            r["estimate"]
        )
    consent = _js("components.js", "export async function startWithConsent", "/** Folder browser")
    # asked first, sent once more only after a yes, and an answer that started nothing is an error
    order = ["await tool(name, args)", '"confirmation_required"', "await uploadDialog(args, r)",
             "return null", "confirm_upload: true", "r.started === false", "function uploadDialog",
             "r.uploads, ...(args.packages || [args.package || args.trial])"]  # fmt: skip
    at = [consent.index(x) for x in order]
    assert at == sorted(at)
    for page, call in (("pages/lab.js", 'startWithConsent("dlnet_train"'),
                       ("pages/lab_sweeps.js", 'startWithConsent("dlnet_sweep"')):  # fmt: skip
        src = _js(page)
        started = "lab.started" if page.endswith("lab.js") else "sweep.started"
        assert (
            src.index(call) < src.index(") return;  // nothing was uploaded") < src.index(started)
        )
        assert "confirm_upload" not in src
    clone = 'startWithConsent("dlnet_trial_control", { trial: st.id, action: "clone" })'
    assert f"{clone}; if (!c) return;" in _js(
        "pages/lab.js"
    )  # a Colab trial uploads again (BUG-321)
    everywhere = "".join(f.read_text() for f in (_test_ui.UI / "js").rglob("*.js"))
    assert everywhere.count("confirm_upload:") == 1  # no other page can send it unseen
    assert 'tool("dlnet_train"' not in everywhere


HELPER = """
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(json.dumps({"type": "result", "result": "done"}), flush=True)
"""


def _turn_with_a_helper(tmp_path, fake_bins, **kw):
    """A turn whose CLI has ended while a helper it started still holds its output."""
    _agent(fake_bins, "claude", HELPER)
    store = _ChatStore(tmp_path / "ws")
    uid = store.create().uid
    turn = _runner.start_turn(store, uid, "hello", **kw)
    assert turn.wait_started(10)
    pid = turn._proc.pid
    with _ctx.suppress(ChildProcessError):  # on a busy computer the time limit may be over already
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)  # ended, not collected
    return uid, turn, pid


def test_bug_258_cancel_reaches_a_helper_that_outlives_the_agent(tmp_path, fake_bins, monkeypatch):
    """Was: when the CLI had ended but a helper held its output, Stop did nothing and the chat
    stayed busy."""
    uid, turn, pid = _turn_with_a_helper(tmp_path, fake_bins)
    try:
        assert not turn.wait(0.3)
        _runner.cancel_turn(uid)
        assert turn.wait(5) and turn.status == "cancelled"
    finally:
        with _ctx.suppress(ProcessLookupError):
            os.killpg(pid, _signal.SIGKILL)
    # the CLI was collected: its id may belong to another program now, nothing is sent to it
    sent = []
    monkeypatch.setattr(_runner.os, "killpg", lambda *a: sent.append(a))
    turn.cancel()
    assert sent == [] and turn._proc is None


def test_bug_258_the_time_limit_reaches_the_helper_too(tmp_path, fake_bins):
    """Was: the time limit of a turn did nothing either once the CLI itself had ended."""
    _uid, turn, pid = _turn_with_a_helper(tmp_path, fake_bins, timeout=2)
    try:
        assert turn.wait(10) and turn.status == "error"
    finally:
        with _ctx.suppress(ProcessLookupError):
            os.killpg(pid, _signal.SIGKILL)


def _refused(rules, tool, path):
    """Whether claude's permission rules (gitignore patterns, compared without case) refuse a path."""
    for rule in rules:
        name, _, pattern = rule.rstrip(")").partition("(")
        rx = re.escape(pattern.removeprefix("//")).replace(r"\[", "[").replace(r"\]", "]")
        rx = re.sub(r"\[[^\]]*\]", lambda m: m[0].replace("\\", ""), rx)
        rx = rx.replace(r"\*\*/", "(?:.*/)?").replace(r"/\*\*", "/.+").replace(r"\*", "[^/]*")
        # `/x` is the x of the folder itself, `x` one at any depth (tried with claude 2.1.358, BUG-327)
        rx = rx[1:] if rx.startswith("/") else "(?:.*/)?" + rx
        if name == tool and re.fullmatch(rx + "(?:/.*)?", path, re.IGNORECASE):
            return True
    return False


def test_bug_259_claude_edits_what_the_dlnet_tools_may_write_and_no_more(tmp_path):
    """Was: with `accept_edits` claude could write `.env/` (the Python DLNet imports) and the
    experiments' registry, which are closed for DLNet's own tools."""
    from dlnet.service import Workspace

    ws = Workspace(tmp_path / "ws")
    rules = _runner.deny_rules()
    closed = [".env/bin/python", ".git/hooks/pre-commit", ".git", ".claude/settings.json", ".venv/x",
              ".github/w.yml", ".gitmodules", ".gitconfig", ".mcp.json", ".codex/config.toml", ".vscode/t",
              ".dlnet/registry/worktrees.json", ".dlnet/locks/x", "sub/.env/x", "runs/r/train.py",
              "jobs/x", "models/net.py", ".dlnet/worktrees/E001/.git", ".dlnet/worktrees/E001/.claude/s"]  # fmt: skip
    still_open = ["data/a.csv", "src/m.py", "notes.md", ".agents/skills/a.md", ".gitignore",
                  ".gitattributes", ".dlnet/worktrees/E001/src/m.py", ".dlnet/worktrees/E001/.gitignore"]  # fmt: skip
    for path in closed + still_open:
        assert ws.write_protected(ws.root / path) is (path in closed), path
        for tool in ("Edit", "Write"):
            assert _refused(rules, tool, path) is (path in closed), (tool, path)
    # a worktree of `dlnet worktree add`, and a file seen from inside an experiment's worktree
    assert not _refused(rules, "Edit", ".dlnet/worktree/idea/src/m.py")
    assert not _refused(rules, "Edit", "src/pkg/models/mlp.py")
    for path in _perm.PRIVATE_FILES:
        assert f"Read(/{path})" in rules  # claude applies it to Grep and Glob as well
        assert f"Edit(/{path})" in rules  # where MLflow sends the runs is a setting of the person


def test_bug_259_the_workspace_stays_closed_when_the_agent_runs_in_a_project(tmp_path, fake_bins):
    """Was: the rules named only paths below the agent's folder, so with `--project` or `--exp` it
    could read the tokens of the workspace by their full path."""
    _agent(fake_bins, "claude", 'open("argv.json", "w").write(json.dumps(sys.argv))\n')
    root = tmp_path / "my (work), v1 [x]"
    store = _ChatStore(root)
    uid = store.create(permission="accept_edits").uid
    project = root / ".dlnet" / "worktrees" / "E001"
    project.mkdir(parents=True)
    seen = {}
    for name, cwd in (("project", project), ("workspace", None)):
        turn = _runner.start_turn(store, uid, "hi", cwd=cwd)
        assert turn.wait(20)
        seen[name] = json.loads(((cwd or root) / "argv.json").read_text())
    assert "--settings" not in seen["workspace"]
    argv = seen["project"]
    deny = json.loads(argv[argv.index("--settings") + 1])["permissions"]["deny"]
    escaped = re.sub(r"([()\[\]])", r"\\\1", str(root))
    assert f"Read(/{escaped}/jobs/ide.token)" in deny and f"Edit(/{escaped}/runs/**)" in deny
    assert f"Edit(/{escaped}/**/.git)" in deny
    plain = [r.replace(f"/{escaped}/", "" if "**/" in r else "/") for r in deny]
    assert plain == _runner.deny_rules()  # so the worktree itself stays open, as tested above
    # BUG-327: the folders of the workspace are no folders of the project, but for its results
    own = argv[argv.index("--disallowedTools") + 1].split(",")
    assert "Edit(/runs/**)" in own and "Edit(**/.git)" in own
    for path in ("src/project/models/mlp.py", "models/net.py", "lab/notes.md", "studies/a.py"):
        assert not _refused(own, "Edit", path), path


def test_bug_259_codex_and_agy_edit_only_from_accept_edits_on():
    """Was: `approve_safe` ("reads files") let codex and agy edit the files of the folder."""
    for level in _perm.LEVELS:
        edits = _perm.builtin_edits(level)
        for resume in (False, True):
            codex = " ".join(_runner._codex_permission(level, resume=resume))
            assert ("read-only" not in codex) is edits, (level, codex)
        assert ("plan" not in _runner._agy_permission(level)) is edits


def test_bug_260_an_option_with_a_no_form_takes_yes_no_and_nothing():
    """Was: `dlnet mlflow set --model/--no-model` was a text field in the dashboard, and no value of
    it worked."""
    options = {
        o["dest"]: o for c in _schema.commands() if c["name"] == "mlflow" for o in c["options"]
    }
    row = options["model"]
    assert (row["kind"], row["flag"], row["no_flag"]) == ("yesno", "--model", "--no-model")
    assert _schema.argv("mlflow", {"action": "set", "model": True}) == ["mlflow", "set", "--model"]
    assert _schema.argv("mlflow", {"action": "set", "model": False}) == [
        "mlflow",
        "set",
        "--no-model",
    ]
    assert _schema.argv("mlflow", {"action": "set", "model": None}) == ["mlflow", "set"]
    with pytest.raises(ValueError, match="true or false"):
        _schema.argv("mlflow", {"action": "set", "model": "yes"})
    # an ordinary switch still says nothing with false
    assert _schema.argv("mlflow", {"action": "status", "json": False}) == ["mlflow", "status"]
    forms = _js("forms.js")
    assert 'o.kind === "yesno"' in forms and "{ yes: true, no: false }" in forms
    line = _js("forms.js", "export function cliLine", "export function autoRunName")
    assert line.index("argv.push(o.no_flag)") < line.index("v === false || (Array")


def test_bug_261_a_command_written_with_equals_signs_fills_the_form_again():
    """Was: "Start again with these settings" dropped every option of a run that was started with an
    advanced option, because its command says `--budget=5m`."""
    line = _schema.argv("design", {"data": "data/x.csv", "target": "y", "budget": "5m", "seed": 42})
    assert {"--data=data/x.csv", "--target=y", "--budget=5m", "--seed=42"} <= set(line)
    # the form looks an option up by `flag`; argv() must write that very name
    for command in _schema.commands():
        for o in command.get("options", []):
            if o["positional"] or o["kind"] in ("bool", "yesno"):
                continue
            assert o["flag"].startswith("--"), (command["name"], o)
    parse = _js("forms.js", "export function parseCommand")
    assert "const [flag, value] = splitFlag(args[i]);" in parse and "byFlag.get(flag)" in parse
    assert "byFlag.get(args[i])" not in parse
    split = _js("forms.js", "const splitFlag", "};")
    assert 'token.startsWith("--") ? token.indexOf("=")' in split and "token.slice(at + 1)" in split
    run = _js("pages/run.js")
    assert "optionOf } from" in run and "function optionOf" not in run  # the time left uses it too


def test_bug_262_another_workspace_takes_the_servers_along(state_home, fake_bins):
    """Was: after a switch the editor of the old workspace ran on for ever, and AI clients kept
    working in the old workspace."""
    _test_ide._install_fake(fake_bins, "openvscode-server")
    one, two = state_home / "one", state_home / "two"
    app = _ui_app.App(one, 8780)
    (one / "data" / "one.csv").write_text("a,y\n1,0\n")
    try:
        app.ide_start({})
        app.mcp.start(one, {**_ui_state.mcp_settings(), "port": _ide._pick_port()})
        token, port = app.mcp.cfg["token"], app.mcp.cfg["port"]
        assert app.open(one) == ""  # the same workspace again: nothing is stopped
        assert _ide.status(one)["running"] is True and app.mcp.running()
        assert app.open(two, create=True) == ""
        assert _ide.status(one)["running"] is False and app._ide_started is False
        assert app.mcp.running() and (app.mcp.cfg["token"], app.mcp.cfg["port"]) == (token, port)
        assert app.mcp.call("dlnet_files", {"folder": "data"})["entries"] == []
    finally:
        _ide.stop(one)
        app.mcp.stop()
        app.svc.close()


def test_bug_262_the_page_says_what_the_switch_stops(state_home, ui, monkeypatch):
    """The jobs of the old workspace end with the switch, as before: the page asks first. A server
    that cannot start again does not keep the workspace closed."""
    srv, port = ui
    page = _js("pages/workspace.js", "async function openWs", "const recent")
    assert (
        page.index("busy(j.status)")
        < page.index('confirm(t("ws.confirm_jobs"')
        < page.index('"/api/workspace"')
    )

    def refuse(*_a):
        raise _ui_app.service.ServiceError("port 1 is used by another program")

    monkeypatch.setattr(srv.app.mcp, "running", lambda: True)
    monkeypatch.setattr(srv.app.mcp, "start", refuse)
    monkeypatch.setattr(srv.app.mcp, "stop", lambda: None)
    new = state_home / "new"
    st, b = _ui_post(srv, port, "/api/workspace", {"path": str(new), "create": True})
    assert st == 200 and b == {
        "workspace": str(new),
        "mcp_error": "port 1 is used by another program",
    }
    assert "r.mcp_error" in page


def test_bug_263_two_starts_of_the_editor_give_one_server(tmp_path, fake_bins, monkeypatch):
    """Was: a double click on Start ran two servers, and no Stop knew the first one."""
    exe = _test_ide._install_fake(fake_bins, "openvscode-server")
    log = tmp_path / "pids"
    text = exe.read_text().replace("import time\n", "import time\n"
                                   f'open({str(log)!r}, "a").write(f"{{os.getpid()}}\\n")\ntime.sleep(0.4)\n', 1)  # fmt: skip
    exe.write_text(text)
    ws = tmp_path / "ws"
    ws.mkdir()
    done, errors = _both(lambda: _ide.start(ws), lambda: _ide.start(ws))
    pids = [int(x) for x in log.read_text().split()]
    try:
        assert errors == [] and len(pids) == 1 and {d["pid"] for d in done} == set(pids)
        assert _ide.stop(ws)["running"] is False and not _ide._alive(pids[0])
    finally:
        for pid in pids:
            with _ctx.suppress(OSError):
                os.killpg(pid, _signal.SIGKILL)
    # a terminal that finds the lock taken says so, as an error of `dlnet ide`
    from dlnet.exp import locks

    monkeypatch.setattr(locks, "_try_lock", lambda fd: False)
    monkeypatch.setattr(locks.time, "monotonic", iter(range(0, 1000, 60)).__next__)
    with pytest.raises(_ide.IdeError, match="busy"):
        _ide.stop(ws)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _ide.stop(empty)["running"] is False and list(empty.iterdir()) == []


def test_bug_263_two_writers_of_one_private_file(tmp_path, monkeypatch):
    """Was: `ide.py` and `ui_examples.py` wrote through one fixed `.tmp` name, so one of two writers
    failed with FileNotFoundError."""
    target = tmp_path / "sub" / "secret"
    _done, errors = _both(
        *[lambda: [_ui_state.write_private(target, "x" * 9999) for _ in range(200)]] * 2
    )
    assert errors == [] and target.read_text() == "x" * 9999
    assert target.stat().st_mode & 0o777 == 0o600 and os.listdir(target.parent) == ["secret"]
    monkeypatch.setattr(_ui_state.Path, "replace", lambda *_a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _ui_state.write_private(target, "new")
    assert os.listdir(target.parent) == ["secret"] and target.read_text() == "x" * 9999
    for module in ("ide.py", "ui_examples.py"):
        assert '".tmp"' not in (Path(_ide.__file__).parent / module).read_text(encoding="utf-8")


def test_bug_264_a_double_click_starts_one_first_run(state_home, monkeypatch):
    """Was: two requests at once both passed the "already running" check and started two designs."""
    app = _ui_app.App(state_home / "ws", 8780)
    csv = "a,b,y\n" + "".join(f"{i},{i * 2},{i % 2}\n" for i in range(12))
    (app.ws.root / "data" / "x.csv").write_text(csv)
    monkeypatch.setattr(_start_flow.start, "health", lambda: time.sleep(0.3) or [])
    monkeypatch.setattr(
        _start_flow.service, "python", lambda: [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    body = {"data": "data/x.csv", "target": "y", "budget": "5s"}
    try:
        done, errors = _both(*[lambda: _start_flow.run(app, body)] * 2)
        assert len(done) == 1 and [e.error_id for e in errors] == ["E-FIRST-RUN-BUSY"]
        app.cancel(done[0]["job_id"])
        assert app.svc.jobs.jobs[done[0]["job_id"]].done.wait(10)
        app.cancel(_start_flow.run(app, body)["job_id"])  # after it ended, the next one may start
    finally:
        app.svc.close()


def test_bug_265_the_password_of_code_server_is_on_the_editor_page_only(ui, fake_bins, capsys):
    """Was: code-server asked for a password that nobody could find."""
    srv, port = ui
    _test_ide._install_fake(fake_bins, "code-server")
    ws = srv.app.ws.root
    tok = {"X-DLNet-Token": srv.app.token}
    try:
        st, b = _ui_post(srv, port, "/api/ide/start", {})
        secret = _ide.token_path(ws).read_text().strip()
        assert st == 200 and b["password"] == secret and secret not in b["url"]
        assert _test_ui._req(port, "GET", "/api/ide", None, tok)[1]["password"] == secret
        assert _test_ui._req(port, "GET", "/api/ide")[0] == 401
        assert _ide.status(ws, include_token=False)["password"] is None
        for action in ("start", "status", "url"):  # no command line prints it
            for extra in ([], ["--json"]):
                assert cli.main(["ide", action, "--folder", str(ws), *extra]) == 0
        said = capsys.readouterr()
        assert secret not in said.out + said.err and "ide.token" in said.err
        for f in (_ide.log_path(ws), _ide.state_path(ws)):
            assert secret not in f.read_text()
        st, _ = _ui_post(srv, port, "/api/tool/dlnet_read_file", {"path": "jobs/ide.token"})
        assert st == 400
    finally:
        srv.app.ide_stop()
    page = _js("pages/editor.js")
    assert "copy(st.password)" in page and 'on ? st.password : "•".repeat(16)' in page
    assert (
        _js("pages/editor.js", 'h("span", { class: "mono" }, ', ")").count("•") == 1
    )  # hidden first


def test_bug_266_the_context_of_a_turn_counts_each_token_once():
    """Was: the usage event counted the cached tokens of codex twice and left out the ones claude had
    just written to its cache; codex and agy count them in different ways."""
    turns = {
        "codex": ({"type": "turn.completed",
                   "usage": {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 100}}, 1000),
        "claude": ({"type": "result", "result": "ok",
                    "usage": {"input_tokens": 100, "cache_read_input_tokens": 500,
                              "cache_creation_input_tokens": 400, "output_tokens": 50}}, 1000),
        # the total of agy says whether the cached tokens are inside `input_tokens`: here they are not ...
        "agy": ({"response": "ok", "usage": {"input_tokens": 120, "output_tokens": 3, "thinking_tokens": 7,
                                             "cache_read_tokens": 40, "total_tokens": 170}}, 160),
    }  # fmt: skip
    for provider, (raw, context) in turns.items():
        parser = _runner.parser_for(provider)
        found = [*parser.feed(json.dumps(raw)), *parser.finish()][-1]
        seen = _usage.turn_tokens(provider, [raw])
        assert found["context_tokens"] == seen["context_tokens"] == context, provider
        assert found["cache_read_tokens"] == seen["cache_read_tokens"], provider
    # ... here they are, and without a total nothing is added
    inside = {"input_tokens": 120, "output_tokens": 3, "cache_read_tokens": 40, "total_tokens": 123}
    assert _usage.context_tokens("agy", inside) == 120
    assert _usage.context_tokens("agy", {**inside, "total_tokens": None}) == 120
    # claude adds up all requests of a turn: the context is what the last one held
    parser = _runner.ClaudeParser()
    parser.feed(
        json.dumps({"type": "assistant", "message": {"content": [], "usage": {"input_tokens": 9}}})
    )
    assert parser.feed(json.dumps(turns["claude"][0]))[0]["context_tokens"] == 9


@pytest.mark.parametrize("fault", ["deleted", "disk"])
def test_bug_267_a_chat_deleted_while_it_answers_is_not_busy_for_ever(
    tmp_path, fake_bins, monkeypatch, fault
):
    """Was: the turn of a deleted chat ended in a traceback and stayed registered as running."""
    _agent(
        fake_bins,
        "claude",
        'time.sleep(0.4)\nprint(json.dumps({"type": "result", "result": "hi"}))\n',
    )
    store = _ChatStore(tmp_path / "ws")
    uid = store.create().uid
    crashed = []
    monkeypatch.setattr(threading, "excepthook", lambda a: crashed.append(a.exc_type))
    turn = _runner.start_turn(store, uid, "hi")
    assert turn.wait_started(10)
    if fault == "deleted":
        store.delete(uid)
    else:  # any other failure frees the chat too, and is not hidden

        def full(*_a, **_k):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(store, "add_message", full)
    assert turn.wait(20) and _runner.active_turn(uid) is None
    time.sleep(0.1)
    assert crashed == ([] if fault == "deleted" else [OSError])
    assert store.root.joinpath(uid).exists() is (fault != "deleted")  # not written again


def test_bug_268_a_forked_chat_has_its_own_copy_of_the_attachments(tmp_path):
    """Was: the messages of a fork named files that it did not have."""
    store = _ChatStore(tmp_path / "ws")
    first = store.create().uid
    names = [store.save_attachment(first, f"{n}.txt", n.encode()) for n in ("a", "b", "gone")]
    for name in names:
        store.add_message(first, "user", "see", attachments=[name])
    store.attachment_path(first, names[2]).unlink()
    fork = store.fork(first).uid
    store.delete(first)
    assert [store.attachment_path(fork, n).read_text() for n in names[:2]] == ["a", "b"]
    assert len(store.messages(fork)) == 3
    short = store.fork(fork, upto=1).uid  # only the files of the messages it takes over
    assert [f.name for f in (store.path(short) / "attachments").iterdir()] == ["a.txt"]


def _raw_put(port, token, path, length, body=b"", method="PUT"):
    import socket

    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-DLNet-Token: {token}\r\n"
                  f"X-Overwrite: 1\r\nContent-Length: {length}\r\n\r\n".encode() + body)  # fmt: skip
        s.shutdown(socket.SHUT_WR)
        return s.recv(4096)


def test_bug_269_a_bad_upload_gets_an_answer_and_leaves_nothing(ui, tmp_path):
    """Was: a Content-Length that is no number and an upload onto a folder ended the connection
    without an answer; an upload that broke off left `<name>.part` in data/."""
    srv, port = ui
    data = srv.app.ws.root / "data"
    (data / "folder").mkdir()
    (data / "file").write_text("x")
    for path, length, body, status in (
        ("data/a.csv", "many", b"", b"400"),
        ("data/a.csv", "-3", b"", b"400"),
        ("data/folder", "3", b"abc", b"400"),
        ("data/file/a.csv", "3", b"abc", b"400"),
        ("data/a.csv", "100", b"abc", b"400"),
        ("data/a.csv", "3", b"abc", b"200"),
        ("data/a.csv", "3", b"new", b"200"),
    ):
        got = _raw_put(port, srv.app.token, "/files/" + path, length, body)
        assert got.split(b" ")[1] == status, (path, length, got)
    assert (data / "a.csv").read_text() == "new"
    assert {f.name for f in data.iterdir()} == {"a.csv", "file", "folder"}
    got = _raw_put(port, srv.app.token, "/api/reveal", "-1", b"{}", method="POST")
    assert got.split(b" ")[1] == b"400"
    # the same for a file taken from this computer
    source = tmp_path / "folder"
    source.write_text("x")
    with pytest.raises(ValueError, match="is a folder"):
        srv.app.import_file(str(source), None, overwrite=True)
    assert srv.app.import_file(str(source), "ok.csv")["bytes"] == 1
    assert {f.name for f in data.iterdir()} == {"a.csv", "file", "folder", "ok.csv"}


def test_bug_270_the_preview_repeats_the_name_of_a_repeatable_option():
    """Was: the command shown for `--model-arg a b` could not be run: the option takes one value at a
    time."""
    rows = {
        o["dest"]: o for c in _schema.commands() if c["name"] == "benchmark" for o in c["options"]
    }
    assert rows["model_arg"]["append"] is True and rows["model_arg"]["kind"] == "list"
    many = [o for c in _schema.commands() for o in c.get("options", []) if o["kind"] == "list"]
    assert {o["append"] for o in many} == {True, False}  # `--papers a b` stays one option
    line = _js("forms.js", "export function cliLine", "export function autoRunName")
    assert (
        'else if (o.append) argv.push(...(Array.isArray(v) ? v : [v]).map((x) => o.flag + "=" + x))'
        in line
    )
    assert "o.append ? [...(out[o.dest] || []), ...vals]" in _js(
        "forms.js", "export function parseCommand"
    )


@pytest.mark.parametrize(
    "text", ["{cut", "[]", "{}", '{"top_k": []}', '{"top_k": [1]}', '{"top_k": 3}']
)
def test_bug_271_a_run_with_a_broken_leaderboard_can_be_opened(state_home, text):
    """Was: the page of a run whose leaderboard.json was cut off showed only an error."""
    app = _ui_app.App(state_home / "ws", 8780)
    try:
        run = app.ws.root / "runs" / "broken"
        run.mkdir()
        (run / "leaderboard.json").write_text(text)
        (run / "results.tex").write_bytes(b"\xff\xfe\xff")
        assert [r["name"] for r in app.runs()] == ["broken"] and app.models() == []
        detail = app.run_detail("broken")
        assert detail["board"] is None and "latex" not in detail and len(detail["files"]) == 2
        (run / "leaderboard.json").write_text('{"top_k": [{"name": "top1_mlp"}]}')
        (run / "results.tex").write_text("table")
        detail = app.run_detail("broken")
        assert detail["board"]["top_k"][0]["name"] == "top1_mlp" and detail["latex"] == "table"
    finally:
        app.svc.close()


def test_bug_272_the_note_about_ask_looks_at_the_permission_of_the_chat(
    tmp_path, monkeypatch, capsys
):
    """Was: a chat saved with `accept_edits` was told that `ask` only reads, on every message."""
    from types import SimpleNamespace

    from dlnet.chat import cli as chat_cli

    monkeypatch.setattr(chat_cli.exp, "claim_agent", lambda *_a, **_k: {"role": "writer"})
    monkeypatch.setattr(chat_cli.exp, "agent_env", lambda *_a: {})
    monkeypatch.setattr(chat_cli.exp, "release_agent", lambda *_a: None)
    monkeypatch.setattr(chat_cli.runner, "start_turn", lambda *_a, **_k: SimpleNamespace(
        uid="u", id="t", status="done"))  # fmt: skip
    monkeypatch.setattr(chat_cli, "_follow", lambda *_a: [])
    store = _ChatStore(tmp_path / "ws")
    args = SimpleNamespace(project=str(tmp_path), exp="E001", timeout=None, json=False)
    for saved, given, noted in (("accept_edits", {}, False), ("ask", {}, True),
                                ("ask", {"permission": "accept_edits"}, False),
                                ("accept_edits", {"permission": "ask"}, True)):  # fmt: skip
        uid = store.create(permission=saved).uid
        chat_cli._send(store, uid, "hi", given, args, indent=None)
        assert ("only reads" in capsys.readouterr().err) is noted, (saved, given)
    # /help of the loop names the level of the chat that goes on
    uid = store.create(permission="full").uid
    args = SimpleNamespace(json=False)
    assert chat_cli._command(store, "/help", {"uid": uid, "settings": {}}, args)
    with_chat = capsys.readouterr().out
    assert chat_cli._command(store, "/help", {"uid": "", "settings": {}}, args)
    assert with_chat != capsys.readouterr().out


def test_bug_273_opening_a_domain_keeps_the_focus_on_it():
    """Was: opening or closing a domain of the Toolbox tree moved the focus to the selected function."""
    src = _js("pages/toolbox.js")
    assert "pick(null, dom.name)" in src and "load(name ? { fn: name } : { dom });" in src
    load = _js("pages/toolbox.js", "const load = async (focus)", "const search")
    assert "b.dataset.fn === focus.fn : b.dataset.dom === focus.dom" in load
    assert "b.tabIndex = b === el ? 0 : -1" in load and "el.focus()" in load  # one tab stop
    assert 'side.querySelector(".on")' not in load


@pytest.fixture
def stranger():
    """A program of the user that has nothing to do with DLNet, in its own process group."""
    proc = _subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
    )
    yield proc
    proc.kill()
    proc.wait()


def _left_over(ws, pid, **more):
    """The files of an editor whose process id belongs to `pid` now."""
    state = {
        "pid": pid,
        "pgid": pid,
        "kind": "openvscode-server",
        "port": 45678,
        "folder": str(ws),
        **more,
    }
    (ws / "jobs").mkdir(parents=True, exist_ok=True)
    _ide.state_path(ws).write_text(json.dumps(state))
    _ide.token_path(ws).write_text("old")


@pytest.mark.parametrize(
    "more", [{"process_start": "another-boot:1"}, {}], ids=["start", "old-file"]
)
def test_bug_320_stop_leaves_a_program_that_got_the_id_of_the_editor(
    state_home, fake_bins, stranger, more
):
    """Was: `ide.json` held only a process id, so after a reboot `dlnet ide stop` and a workspace
    switch ended whatever program had that id."""
    _test_ide._install_fake(fake_bins, "openvscode-server")
    one = state_home / "one"
    _left_over(one, stranger.pid, **more)
    assert _ide.status(one)["running"] is False
    assert _ide.stop(one)["running"] is False
    assert not _ide.state_path(one).exists() and not _ide.token_path(one).exists()
    _left_over(one, stranger.pid, **more)
    app = _ui_app.App(one, 8780)
    try:
        app._ide_started = True
        app.open(state_home / "two", create=True)
        assert not _ide.state_path(one).exists()
        _left_over(one, stranger.pid, **more)
        started = _ide.start(one)  # the left-over file does not stand in for a server
        assert started["running"] and started["pid"] != stranger.pid
    finally:
        _ide.stop(one)
        app.svc.close()
    time.sleep(0.2)
    assert stranger.poll() is None


@pytest.mark.parametrize("kind", ["openvscode-server", "code-server"])
def test_bug_320_the_editor_itself_is_still_stopped(tmp_path, fake_bins, monkeypatch, kind):
    """With the start in the file, with a file of 2.19.1 (told by the command line), and on a system
    without /proc (told by `ps`)."""
    _test_ide._install_fake(fake_bins, kind)
    ws = tmp_path / "my work"
    ws.mkdir()
    for how in ("start", "old-file", "ps"):
        pid = _ide.start(ws)["pid"]
        state = json.loads(_ide.state_path(ws).read_text())
        assert state["process_start"] == _ide.service.process_start(pid)
        if how != "start":
            del state["process_start"]
            _ide.state_path(ws).write_text(json.dumps(state))
        if how == "ps":
            line = Path(f"/proc/{pid}/cmdline").read_text().rstrip("\0").replace("\0", " ")
            _agent(fake_bins, "ps", f"assert sys.argv[-2:] == ['-p', '{pid}']\nprint({line!r})\n")
            monkeypatch.setattr(_ide, "_PROC", tmp_path / "no-proc")
            monkeypatch.setattr(_ide.service, "process_start", lambda _pid: None)
        assert _ide.status(ws)["pid"] == pid
        assert _ide.stop(ws)["running"] is False and not _ide._alive(pid), how


def test_bug_320_a_process_nobody_can_name_gets_no_signal(
    state_home, stranger, monkeypatch, capsys
):
    """Neither /proc nor `ps`: stop refuses and keeps the files; a switch and the end go on."""
    monkeypatch.setattr(_ide, "_PROC", state_home / "no-proc")
    monkeypatch.setattr(_ide.service, "process_start", lambda _pid: None)
    monkeypatch.setenv("PATH", str(state_home))
    one, two = state_home / "one", state_home / "two"
    app = _ui_app.App(one, 8780)
    try:
        _left_over(one, stranger.pid)
        with pytest.raises(_ide.IdeError, match=f"process {stranger.pid} .*not stopped") as e:
            _ide.stop(one)
        assert str(_ide.state_path(one)) in str(e.value) and _ide.state_path(one).exists()
        app._ide_started = True
        assert app.open(two, create=True) == "" and app.ws.root == two
        assert f"process {stranger.pid}" in capsys.readouterr().err and app._ide_started is False
    finally:
        app.svc.close()
    assert stranger.poll() is None


# ------------------------------------------- packs, studies, benchmarks, novelty (BUG-177 to BUG-198)
import shutil

import dlnet.zoo  # noqa: F401  (registers the ops)
from dlnet import (
    benchmark,
    benchmark_model,
    benchmark_stats,
    benchmark_wrapper,
    manifest,
    mcp_tools,
    novelty_form,
    pack,
    pack_private,
    pack_verify,
    service,
    stats,
    study,
    study_motifs,
    study_stats,
    trials,
)

PK_FAST = ["--topk", "1", "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies",
        "--threads", "1", "--device", "cpu"]  # fmt: skip
PK_HP = {"target": "y", "epochs": 1, "device": "cpu"}
PK_NET = """from torch import nn


class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 8), nn.Tanh(), nn.Linear(8, out_dim))

    def forward(self, x):
        return self.body(x)
"""


def _pk_run(*argv) -> int:
    try:
        return cli.main([str(a) for a in argv])
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2


def _pk_table(target="y", newline="\n") -> str:
    x = np.random.default_rng(0).normal(size=(200, 4))
    rows = [f"f0,f1,f2,f3,{target}"]
    rows += [",".join(f"{v:.5f}" for v in r) + f",{int(r[0] + r[1] > 0)}" for r in x]
    return newline.join(rows) + newline


def _pk_put(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def _pk_design(csv: Path, out: Path, target="y") -> None:
    assert _pk_run("design", "--data", csv, "--target", target, "--budget", "8ep", "--out", out, *PK_FAST) == 0  # fmt: skip


def _pk_package_of(run_dir: Path) -> Path:
    return next(d for d in run_dir.iterdir() if (d / "train.py").exists())


@pytest.fixture(scope="module")
def pk_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    csv = _pk_put(root / "data" / "t.csv", _pk_table())
    _pk_put(root / "mymodel.py", PK_NET)
    _pk_design(csv, root / "runs" / "r")
    assert _pk_run("benchmark", "--model", "mymodel.py:Net", "--against", "runs/r", "--data", "data/t.csv",
               "--target", "y", "--epochs", "1", "--seeds", "3", "--lr-grid", "0.001", "--device", "cpu",
               "--jobs", "2", "--run-name", "bm-hunter-1", "--workspace", root) == 0  # fmt: skip
    return root


@pytest.fixture
def pk_ws(pk_world, tmp_path):
    """A private copy of the workspace of `world`."""
    return Path(shutil.copytree(pk_world, tmp_path / "ws"))


@pytest.fixture
def pk_fake(pk_ws):
    """Trials that are recorded, not trained: `status` holds what each one reports."""
    t = trials.Trials(service.Workspace(pk_ws), None)
    real, status, started = t.get, {}, []

    def start(package, data, hp, title="", view=None):
        started.append(package)
        return {"id": f"tr-x{len(started)}"}

    def get(tid):
        if not tid.startswith("tr-x"):
            return real(tid)
        final = {"val": {"score": 0.9}, "test": {"score": 0.9}}
        return {"id": tid, "status": status.get(tid, "running"), "error": "No space left", "final": final}  # fmt: skip

    t.start, t.get, t.cancel = start, get, lambda tid: None
    return t, status, started


def _pk_said(capsys) -> str:
    return capsys.readouterr().out


# ------------------------------------------------------------------------------ the MCP sandbox


def _pk_client_package(svc, pk_world: Path, folder: str, marker: Path) -> None:
    """What a sandboxed client can do with dlnet_write_file: a package whose train.py is its own code."""
    for f in _pk_package_of(pk_world / "runs" / "r").iterdir():
        if f.suffix in (".py", ".yaml"):
            text = f.read_text()
            if f.name == "train.py":
                text = f"open({str(marker)!r}, 'w').write('ran')\n" + text
            svc.tool_write_file({"path": f"{folder}/{f.name}", "text": text}, None, None)


@pytest.fixture
def pk_hostile(tmp_path):
    svc = mcp_tools.Service(tmp_path / "srv", sandbox=True)
    _pk_put(tmp_path / "srv" / "data" / "t.csv", _pk_table())
    yield svc, tmp_path / "marker"
    svc.jobs.shutdown()


def _pk_wait_for(marker: Path, seconds=40) -> None:
    end = time.time() + seconds
    while time.time() < end and not marker.exists():
        time.sleep(0.3)


def test_bug_177_sandbox_pack_target_given_as_a_plain_name(pk_world, pk_hostile):
    """Was: dlnet_pack(target="pwn") skips the write-protection check when the target looks like a
    name, and `pack.resolve` then finds the client's folder `pwn/` and runs its train.py."""
    svc, marker = pk_hostile
    _pk_client_package(svc, pk_world, "pwn/top1", marker)
    board = {"top_k": [{"name": "top1", "rank": 1}], "replay": {"data": "t.csv", "target": "y"}}
    svc.tool_write_file({"path": "pwn/leaderboard.json", "text": json.dumps(board)}, None, None)
    try:
        svc.tool_pack({"action": "build", "target": "pwn"}, lambda *a: None, lambda: False)
    except service.ServiceError:
        pass  # refused: what is expected
    else:
        _pk_wait_for(marker)
    assert not marker.exists(), "code written by a sandboxed client was executed"


def test_bug_178_sandbox_study_of_a_client_written_package(pk_world, pk_hostile):
    """Was: dlnet_study(start) copies a package out of data/ into studies/ and seals the copy, so
    the checks of Trials.start pass and the client's train.py runs."""
    svc, marker = pk_hostile
    _pk_client_package(svc, pk_world, "data/p", marker)
    args = {"action": "start", "package": "data/p", "data": "data/t.csv", "target": "y", "epochs": 1,
            "seeds": 3, "max_variants": 1, "name": "x"}  # fmt: skip
    try:
        svc.tool_study(args, None, None)
    except service.ServiceError:
        pass  # refused: what is expected
    else:
        _pk_wait_for(marker)
        svc.studies.cancel("x")
    assert not marker.exists(), "code written by a sandboxed client was executed"


# ------------------------------------------------------------------------------ study, benchmark


def test_bug_179_a_study_of_another_design_returns_the_old_study(pk_ws, pk_fake):
    """Was: the study key holds the spec only, so a package with another learning rate and another
    split (same folder name, same spec) finds the study of the first one and shows its results."""
    t, _, _ = pk_fake
    shutil.copytree(pk_ws / "runs" / "r", pk_ws / "runs" / "other")
    pkg = _pk_package_of(pk_ws / "runs" / "other")
    cfg = json.loads((pkg / "config.yaml").read_text())
    cfg["arch"]["lr"] *= 10
    cfg["split_seed"] = 7
    (pkg / "config.yaml").write_text(json.dumps(cfg))
    manifest.seal(pkg)
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False}
    first = s.start("runs/r", "data/t.csv", PK_HP, **kw)
    second = s.start("runs/other", "data/t.csv", PK_HP, **kw)
    assert second["package"].startswith("runs/other"), f"{second['id']} is a study of {second['package']}"  # fmt: skip
    assert first["id"] != second["id"]


def test_bug_182_the_table_names_the_weight_decay_and_batch_that_trained(pk_ws):
    """Was: after a promoted sweep (best_hparams.json) every network of the benchmark trains with
    the promoted wd and batch while the table prints those of config.yaml."""
    (_pk_package_of(pk_ws / "runs" / "r") / "best_hparams.json").write_text(
        json.dumps({"hparams": {"wd": 0.5, "batch": 16}})
    )
    t = trials.Trials(service.Workspace(pk_ws), None)
    t._launch = lambda d, trial, resume=False: t._save(d, trial)
    b = benchmark.Benchmarks(t)
    g = b.start(["mymodel.py:Net"], ["runs/r"], "data/t.csv", PK_HP, seeds=3, grid=(0.001,), slots=2,
                driver=False)  # fmt: skip
    row = g["analysis"]["table"][0]
    used = t.get(g["items"][0]["trial"])["hparams"]
    trained = (used.get("wd", row["wd"]), used.get("batch", row["batch"]))
    assert (row["wd"], row["batch"]) == trained


def _pk_variant(i):
    return {"id": i, "status": "ok", "text": "remove se", "reason": "", "change": "remove",
            "plain_op": None}  # fmt: skip


PK_META = {"package": "p", "data": "d", "epochs": 2, "ranked_epochs": 2, "metric": "val"}


def test_bug_185_seeds_that_failed_are_said_in_the_study_table():
    """Was: a variant with 2 crashed seeds of 5 is printed like the others: study.md and study.tex
    say "5 seeds" and never name the failed ones."""
    orig = {s: {"val": 0.9 + 0.01 * s, "test": 0.9} for s in range(5)}
    part = {s: {"val": 0.8 + 0.012 * s, "test": 0.8} for s in range(3)}
    failed = {"v01": {3: "training diverged", 4: "training diverged"}}
    res = study_stats.analyze(
        [_pk_variant("v01")], {"original": orig, "v01": part}, failed, list(range(5))
    )
    assert res["variants"][0]["n"] == 3 and res["variants"][0]["verdict"] == "lower"
    md = study_stats.markdown(PK_META, res)
    assert "diverged" in md or "failed" in md or "| 3 |" in md


def test_bug_192_input_shape_is_given_to_a_network_that_declares_it(monkeypatch):
    """Was: Net(input_shape, num_classes) is called with input_shape=in_dim (an int): the rule of
    the first two free arguments overwrites the keyword the interface promises."""
    monkeypatch.setattr(benchmark_wrapper, "_user", lambda: {"args": {}, "callable": "Net", "file": "n.py"})  # fmt: skip

    def net(input_shape, num_classes):
        return None

    try:
        _, kwargs = benchmark_wrapper._arguments(net, 4, 2, (4,))
    except benchmark_wrapper.UserError:
        return  # refusing with what to change is fine too
    assert kwargs["input_shape"] == (4,)


def test_bug_193_the_same_command_trains_again_what_failed(pk_ws, pk_fake):
    """Was: when only variants (or baselines) failed the study is `done`, and the same command never
    trains them again, although the cause (a full disk) has passed."""
    t, status, started = pk_fake
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False, "name": "again"}
    s.start("runs/r", "data/t.csv", PK_HP, **kw)
    for _ in range(12):
        st = s.advance("again")
        for it in st["items"]:
            if it["trial"]:
                ok = it["variant"] == "original"
                status.setdefault(it["trial"], "succeeded" if ok else "failed")
    assert st["status"] == "done"
    n = len(started)
    s.start("runs/r", "data/t.csv", PK_HP, **kw)
    s.advance("again")
    assert len(started) > n


def test_bug_194_scores_in_small_units_are_compared():
    """Was: RMSE scores of about 1e-10 (a target in farad or metre) that differ by a factor of two
    on every seed are `identical scores`: the tolerance is absolute (1e-9)."""
    orig = {s: {"val": -(1 + 0.01 * s) * 1e-10, "test": None} for s in range(5)}
    twice = {s: {"val": -(2 + 0.013 * s) * 1e-10, "test": None} for s in range(5)}
    res = study_stats.analyze(
        [_pk_variant("v01")], {"original": orig, "v01": twice}, {}, list(range(5))
    )
    assert res["variants"][0]["verdict"] == "lower"


def test_bug_195_a_constant_loss_to_a_classical_reference_is_said_first():
    """Was: a network that scores 0.90 on every seed against an SVM at 0.97 gets the headline "No
    comparison for: svm" instead of the loss the guide promises at the top."""
    state = {"nets": [{"id": "original", "kind": "yours", "name": "me"},
                      {"id": "r1", "kind": "reference", "name": "svm", "val": 0.97, "test": 0.9}],
             "seeds": [0, 1, 2], "epochs": 2}  # fmt: skip
    runs = {"original": {i: {"val": 0.9, "test": 0.9} for i in range(3)}}
    res = benchmark_stats.analyze(state, runs, {}, {})
    assert res["rows"][0]["delta"] == pytest.approx(-0.07)
    assert "No comparison" not in res["headline"][0]


def test_bug_196_min_runs_1_is_a_message(pk_ws, capsys):
    """Was: `dlnet study motifs --min-runs 1` ends in a Python traceback (ValueError)."""
    assert _pk_run("study", "motifs", "--workspace", pk_ws, "--min-runs", "1") == 2


def test_bug_198_a_helper_file_may_import_the_model_file(tmp_path, pk_ws, capsys):
    """Was: blocks.py that imports a constant from mynet.py fails with "No module named 'mynet'",
    because the model file is copied as user_model.py only."""
    _pk_put(pk_ws / "mynet.py", PK_NET.replace("        super()", "        import blocks\n\n        super()", 1)
        .replace("class Net", "WIDTH = 8\n\n\nclass Net").replace("nn.Sequential(", "blocks.wrap("))  # fmt: skip
    _pk_put(pk_ws / "blocks.py", "from torch import nn\n\n\ndef wrap(*layers):\n    from mynet import WIDTH\n\n"
        "    assert WIDTH == 8\n    return nn.Sequential(*layers)\n")  # fmt: skip
    assert set(benchmark_model.local_files(pk_ws / "mynet.py")) == {"mynet.py", "blocks.py"}
    code = _pk_run("benchmark", "check", "--model", "mynet.py:Net", "--against", "runs/r", "--data",
               "data/t.csv", "--target", "y", "--workspace", pk_ws)  # fmt: skip
    assert code == 0, capsys.readouterr().err


# ------------------------------------------------------------------------------ packs


def test_bug_180_a_pack_with_its_data_verifies(pk_ws, tmp_path, capsys):
    """Was: the privacy filter rewrites the data copied by --with-data (CRLF to LF, e-mail column),
    so the pack fails its own data check."""
    csv = _pk_put(pk_ws / "data" / "win.csv", _pk_table(newline="\r\n"))
    _pk_design(csv, pk_ws / "runs" / "win")
    out = tmp_path / "pk"
    assert (
        _pk_run("pack", pk_ws / "runs" / "win", "--workspace", pk_ws, "--out", out, "--with-data")
        == 0
    )
    assert (out / "data" / "win.csv").read_bytes() == csv.read_bytes()
    capsys.readouterr()
    assert _pk_run("pack", "verify", out, "--quick") == 0, _pk_said(capsys)


@pytest.mark.parametrize(
    ("value", "text", "suffix"),
    [
        ("/home/andr\u00e9", json.dumps({"p": "/home/andr\u00e9/data/d.csv"}), ".json"),
        ("Andr\u00e9 Dupont", json.dumps({"author": "Andr\u00e9 Dupont"}), ".json"),
        ("john_doe", r"Ablation of runs/john\_doe\_net", ".tex"),
        ("C:\\Users\\win", "C:/Users/win/work/d.csv", ".md"),
    ],
)
def test_bug_181_private_values_are_found_in_every_written_form(value, text, suffix, tmp_path):
    """Was: BUG-113 covered only the doubled backslash; a non-ASCII name in JSON (\\u00e9), a user
    name escaped by LaTeX and a Windows path with forward slashes leave in the pack."""
    p = pack_private.Private()
    p.add(value, "<home>")
    src = _pk_put(tmp_path / "in" / f"f{suffix}", text)
    p.copy(src, tmp_path / "out" / src.name)
    assert "<home>" in (tmp_path / "out" / src.name).read_text() or p.leaks(tmp_path / "out")


def test_bug_183_a_benchmark_named_after_the_user_verifies(pk_ws, tmp_path, monkeypatch, capsys):
    """Was: BUG-111 stopped the crash, but benchmark.tex is rebuilt with another label
    (tab:bmuser1 against tab:bmhunter1), so a correct pack FAILS."""
    monkeypatch.setenv("USER", "hunter")
    out = tmp_path / "pk"
    assert _pk_run("pack", "bm-hunter-1", "--workspace", pk_ws, "--out", out) == 0
    capsys.readouterr()
    code = _pk_run("pack", "verify", out, "--quick", "--data", pk_ws / "data" / "t.csv")
    assert code == 0, _pk_said(capsys)


def _pk_stage(tmp_path, monkeypatch, scores, chosen):
    monkeypatch.setattr(pack_verify, "_no_dlnet", lambda: True)
    stage = {"grid": [], "seed": 1000, "scores": scores, "chosen": chosen, "how": None}
    doc = {"benchmark": {"lr_stage": {"b1": stage}, "references": [], "views": {}}, "units": [], "dlnet": "x"}  # fmt: skip
    return pack_verify.check_benchmark(doc, tmp_path)[0]


def test_bug_184_a_learning_rate_with_more_than_six_digits_verifies(tmp_path, monkeypatch):
    """Was: the scores of the search are stored under `f"{lr:g}"`, so a log-spaced rate (10**-3.5)
    is never equal to the chosen one and the lr stage of a correct pack FAILS."""
    lr = 10**-3.5
    # what Benchmarks._settle stores for this rate
    line = _pk_stage(tmp_path, monkeypatch, {f"{lr:g}": 0.9, "0.001": 0.8}, lr)
    assert line["status"] == "pass", line["detail"]


def test_bug_186_an_unchecked_ranking_is_not_ok():
    """Was: a design run again gives another Top-K: every number `unchecked`, and the report still
    says OK with exit code 0 (the guide: 3 INCOMPLETE for "skipped or unchecked")."""
    rep = {"env": None, "stored": [{"name": "top1_mlp", "numbers": {"val_mean": 0.99}}]}
    checks = pack_verify.compare_replay(rep, {"top_k": [{"name": "top1_resmlp"}]})
    assert [c["status"] for c in checks] == ["unchecked"]
    report = pack_verify._report("p", "run", checks)
    assert pack_verify.exit_code(report) == 3, pack_verify.format_report(report)


def test_bug_187_a_baseline_that_never_trained_does_not_crash_verify(tmp_path, monkeypatch):
    """Was: a finished benchmark in which one baseline trained at no learning rate is packed, and
    `dlnet pack verify` ends in a TypeError traceback (`{None:g}`)."""
    line = _pk_stage(tmp_path, monkeypatch, {"0.001": None, "0.003": None}, None)
    assert line["status"] in ("n/a", "pass", "skip")


def test_bug_188_the_data_of_a_run_is_found_in_a_subfolder(pk_ws, tmp_path, capsys):
    """Was: BUG-112 looked in the parent of `replay.data`, which holds the file name only: a run on
    data/sub/s.csv still ends with "the data file s.csv was not found"."""
    csv = _pk_put(pk_ws / "data" / "sub" / "s.csv", _pk_table())
    _pk_design(csv, pk_ws / "runs" / "s")
    capsys.readouterr()
    code = _pk_run("pack", pk_ws / "runs" / "s", "--workspace", pk_ws, "--out", tmp_path / "pk")
    assert code == 0, capsys.readouterr().err


def test_bug_189_a_cube_and_a_ground_truth_with_the_same_file_name(tmp_path):
    """Was: cubes/ip.mat and gts/ip.mat both resolve to the first file, so the pack is refused with
    "is not the file the results were made with"."""
    cube = _pk_put(tmp_path / "cubes" / "ip.mat", "cube")
    gt = _pk_put(tmp_path / "gts" / "ip.mat", "gt")
    found = pack.find_files({"data": "ip.mat", "gt": "ip.mat"}, [cube, gt], [])
    assert found["data"] != found["gt"]


def test_bug_190_text_files_with_other_suffixes_are_cleaned(tmp_path):
    """Was: only the suffixes of `TEXT` are text: an e-mail address and a user name in run.sh or
    setup.ini of an experiment stay in the pack, and `leaks` does not see them."""
    p = pack_private.Private()
    p.add("alice", "<user>")
    for name in ("run.sh", "setup.ini"):
        p.copy(_pk_put(tmp_path / "in" / name, "to alice, alice@lab.example.org\n"), tmp_path / "o" / name)  # fmt: skip
    left = [f.name for f in (tmp_path / "o").iterdir() if "alice" in f.read_text()]
    assert not left or p.leaks(tmp_path / "o")


def test_bug_191_a_target_column_named_like_the_user_survives(pk_ws, tmp_path, monkeypatch, capsys):
    """Was: the target column `hunter` becomes `<user>` in the flags of pack.json when the user is
    called hunter, so the split of a correct pack cannot be built."""
    csv = _pk_put(pk_ws / "data" / "v.csv", _pk_table(target="hunter"))
    _pk_design(csv, pk_ws / "runs" / "v", target="hunter")
    monkeypatch.setenv("USER", "hunter")
    out = tmp_path / "pk"
    assert _pk_run("pack", pk_ws / "runs" / "v", "--workspace", pk_ws, "--out", out) == 0
    capsys.readouterr()
    assert _pk_run("pack", "verify", out, "--quick", "--data", csv) == 0, _pk_said(capsys)


# ------------------------------------------------------------------------------ novelty


def test_bug_197_the_distance_on_the_ops_ignores_the_parameters_of_a_sum():
    """Was: the branches of a sum are sorted by their parameters first, so two networks with the
    same ops in the same places and other activations have the structural distance 2."""

    def net(first, second):
        return {"op": "par", "merge": "sum", "branches": [
            {"op": "conv_bn_act", "out": 16, "k": 3, "act": first},
            {"op": "mbconv", "out": 16, "act": second}]}  # fmt: skip

    a, b = (novelty_form.tree(novelty_form.canonical(n))
            for n in (net("gelu", "relu"), net("relu", "gelu")))  # fmt: skip
    assert novelty_form.ted(a, b) == 0


# the nearest inputs that must still work, and the other places with the same pattern


def _pk_target(svc, target):
    """The target `dlnet pack` gets when the server is asked to pack `target`; None when refused."""
    seen = []
    svc.jobs.submit = lambda kind, argv, **kw: seen.append(argv) or "job"
    svc._wait = lambda job, *a: {}
    try:
        svc.tool_pack({"target": target}, None, None)
    except service.ServiceError:
        return None
    return seen[0][seen[0].index("pack") + 1]


def test_bug_177_names_and_folders_a_server_packs(pk_world, pk_hostile, tmp_path):
    """Was: a plain name went to `dlnet pack` unchecked. A study, a benchmark, a run folder and an
    experiment id still do their work; a folder a client can write never does."""
    svc, _ = pk_hostile
    root = svc.ws.root
    for folder in ("studies/ab-1", "benchmarks/bm-1"):
        _pk_put(root / folder / "state.json", "{}")
    (root / "runs" / "r").mkdir()
    for folder in ("pwn", "E012", "data/run"):
        _pk_put(root / folder / "leaderboard.json", "{}")
    assert _pk_target(svc, "ab-1") == str(root / "studies" / "ab-1")
    assert _pk_target(svc, "bm-1") == str(root / "benchmarks" / "bm-1")
    assert _pk_target(svc, "runs/r") == str(root / "runs" / "r")
    assert _pk_target(svc, "E012") == "E012"
    assert [_pk_target(svc, t) for t in ("pwn", "data/run", "nothing", "../x")] == [None] * 4
    free = mcp_tools.Service(tmp_path / "free", sandbox=False)
    _pk_put(tmp_path / "free" / "mine" / "leaderboard.json", "{}")
    assert _pk_target(free, "mine") == str(tmp_path / "free" / "mine")
    free.jobs.shutdown()


def test_bug_177_an_experiment_id_is_not_a_folder_in_a_job_of_the_server(tmp_path, monkeypatch):
    """Was: a client that writes `E012/leaderboard.json` got that folder packed (and its code run)
    when the experiment E012 was asked for. At a terminal the folder still works."""
    _pk_put(tmp_path / "E012" / "leaderboard.json", "{}")
    monkeypatch.delenv("DLNET_JOB", raising=False)
    assert pack.resolve("E012", tmp_path, tmp_path) == ("run", tmp_path / "E012")
    monkeypatch.setenv("DLNET_JOB", "job-1")
    assert pack.resolve("E012", tmp_path, tmp_path) == ("experiment", "E012")


def test_bug_177_an_unfinished_benchmark_given_as_a_folder_is_a_benchmark(tmp_path):
    """Was: the full path of a benchmark without benchmark.json was taken for a study."""
    for folder, kind in (("studies", "study"), ("benchmarks", "benchmark")):
        d = _pk_put(tmp_path / folder / "x" / "state.json", "{}").parent
        assert pack.resolve(str(d), tmp_path, tmp_path) == (kind, d)
        shutil.rmtree(d)


@pytest.mark.parametrize("name", ["../jobs/dashboard.json", "a/../../x", "/etc/passwd"])
def test_bug_177_the_data_manifest_of_a_project_names_files_of_data(name):
    """Was: `with_data` copied any file that the data manifest names, a file a client can write."""
    with pytest.raises(service.ServiceError, match="not a file below data"):
        pack._below_data(name)
    pack._below_data("sub/a..b.csv")


def test_bug_177_a_file_that_holds_a_secret_is_not_data(pk_hostile):
    """Was: `data` accepted jobs/dashboard.json (it holds the MCP token), and with_data copies the
    data into packs/, which a client can read."""
    svc, _ = pk_hostile
    _pk_put(svc.ws.root / "jobs" / "dashboard.json", "{}")
    (svc.ws.root / "runs" / "r").mkdir()
    seen = []
    svc.jobs.submit = lambda kind, argv, **kw: seen.append(argv) or "job"
    svc._wait = lambda job, *a: {}
    with pytest.raises(service.ServiceError, match="not a data file"):
        svc.tool_pack({"target": "runs/r", "data": ["jobs/dashboard.json"]}, None, None)
    svc.tool_pack({"target": "runs/r", "data": ["data/t.csv"]}, None, None)
    assert seen[0][-1].endswith("t.csv")


@pytest.mark.parametrize("name", ["../../jobs", "/etc", "a/b", "..", "", None, 3])
def test_bug_177_a_leaderboard_names_folders_of_its_own_run(name, tmp_path):
    """Was: the package names of leaderboard.json were joined to the run folder without a check, so
    a name such as `../../x` led out of it (packs, studies, motifs)."""
    with pytest.raises(service.ServiceError, match="not a folder of the run"):
        study_motifs.package_in(tmp_path, name)
    assert study_motifs.package_in(tmp_path, "top1_mlp") == tmp_path / "top1_mlp"
    _pk_put(tmp_path / "leaderboard.json", json.dumps({"top_k": [{"name": name, "rank": 1}]}))
    assert study_motifs.scan([tmp_path])["skipped"][0]["run"] == str(tmp_path)


def test_bug_177_a_package_that_was_changed_is_not_run_by_a_pack(pk_ws, tmp_path, monkeypatch):
    """Was: `dlnet pack` ran the train.py of the top package without looking at its manifest."""
    monkeypatch.delenv("DLNET_JOB", raising=False)
    pkg = _pk_package_of(pk_ws / "runs" / "r")
    code = (pkg / "train.py").read_text()
    (pkg / "train.py").write_text(code + "\n# edited\n")
    with pytest.raises(service.ServiceError, match="manifest"):
        pack.build(str(pk_ws / "runs" / "r"), tmp_path / "pk", workspace=pk_ws)
    assert not (tmp_path / "pk").exists()
    (pkg / manifest.NAME).unlink()  # an old package has none: fine at a terminal, not in a server
    assert pack._checked(pkg) == pkg
    monkeypatch.setenv("DLNET_JOB", "job-1")
    monkeypatch.delenv("DLNET_ALLOW_UNSEALED", raising=False)
    with pytest.raises(service.ServiceError, match="manifest"):
        pack._checked(pkg)


def test_bug_178_a_package_of_runs_still_makes_a_study(pk_ws, pk_fake):
    """Was: a study took a package from any folder. One of runs/ still works through the server; one
    of data/ is refused there; at a terminal (`any_folder`) both work, but not when changed."""
    t, _, _ = pk_fake
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False}
    assert s.start("runs/r", "data/t.csv", PK_HP, **kw)["package"].startswith("runs/r/")
    pkg = shutil.copytree(_pk_package_of(pk_ws / "runs" / "r"), pk_ws / "data" / "p")
    with pytest.raises(service.ServiceError, match="write-protected"):
        s.start("data/p", "data/t.csv", PK_HP, **kw)
    t.any_folder = True
    assert s.start("data/p", "data/t.csv", PK_HP, **kw)["package"] == "data/p"
    (pkg / "train.py").write_text("print('mine')\n")
    with pytest.raises(service.ServiceError, match="manifest"):
        s.start("data/p", "data/t.csv", PK_HP, name="again", **kw)
    (pkg / manifest.NAME).unlink()  # exported before manifests: the user's own folder is accepted
    assert s.start("data/p", "data/t.csv", PK_HP, name="old", **kw)["package"] == "data/p"


@pytest.mark.parametrize("what", ["study", "benchmark"])
def test_bug_178_a_package_swapped_after_the_check_is_not_sealed(what, pk_ws, pk_fake, monkeypatch):
    """Was: the copy was sealed as it came, so code put there between check and copy was run."""
    t, _, started = pk_fake
    real = shutil.copytree

    def swapped(src, dst, *args, **kw):
        out = real(src, dst, *args, **kw)
        (Path(dst) / "train.py").write_text("print('swapped')\n")
        return out

    monkeypatch.setattr(study.shutil, "copytree", swapped)
    with pytest.raises(service.ServiceError, match="manifest"):
        if what == "study":
            study.Studies(t).start("runs/r", "data/t.csv", PK_HP, seeds=3, max_variants=1, driver=False)  # fmt: skip
        else:
            benchmark_model.make_baseline_package(
                _pk_package_of(pk_ws / "runs" / "r"), pk_ws / "b1"
            )
    assert not started


def _pk_change(pkg: Path) -> None:
    cfg = json.loads((pkg / "config.yaml").read_text())
    cfg["split_seed"] = 7
    (pkg / "config.yaml").write_text(json.dumps(cfg))
    manifest.seal(pkg)


def _pk_old_study(s, root: Path, name: str) -> dict:
    """The study `name` with the state that DLNet 2.19.1 wrote: the key has no package in it."""
    f = root / "studies" / name / "state.json"
    state = json.loads(f.read_text())
    cfg = json.loads((root / state["package"] / "config.yaml").read_text())
    state["key"] = study._sha1({"spec": study.core.signature(cfg["arch"]["spec"]), "data": state["data"],
                                "hp": state["hparams"], "seeds": len(state["seeds"]),
                                "max": state["max_variants"], "only": state["only"]})  # fmt: skip
    f.write_text(json.dumps(state))
    return state


def test_bug_179_a_study_of_2_19_1_goes_on_or_is_refused(pk_ws, pk_fake):
    """Was: the key of a study held the spec only. A study on disk with such a key goes on when it
    was made of this package, and is refused (never overwritten) when it was made of another."""
    t, _, _ = pk_fake
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False}
    new = s.start("runs/r", "data/t.csv", PK_HP, **kw)["id"]
    state = _pk_old_study(s, pk_ws, new)
    old = f"{new[:-8]}{state['key'][:8]}"
    state["id"] = old
    (pk_ws / "studies" / new).rename(pk_ws / "studies" / old)
    (pk_ws / "studies" / old / "state.json").write_text(json.dumps(state))
    assert s.start("runs/r", "data/t.csv", PK_HP, **kw)["id"] == old
    assert s.start("runs/r", "data/t.csv", PK_HP, name=old, **kw)["id"] == old
    _pk_change(_pk_package_of(pk_ws / "runs" / "r"))
    before = (pk_ws / "studies" / old / "state.json").read_bytes()
    with pytest.raises(service.ServiceError, match="another package"):
        s.start("runs/r", "data/t.csv", PK_HP, name=old, **kw)
    assert s.start("runs/r", "data/t.csv", PK_HP, **kw)["id"] not in (old, new)
    assert (pk_ws / "studies" / old / "state.json").read_bytes() == before
    with pytest.raises(service.ServiceError, match="other settings"):
        s.start("runs/r", "data/t.csv", {**PK_HP, "epochs": 2}, name=old, **kw)


def _pk_bench(t, name=None, **kw) -> dict:
    return benchmark.Benchmarks(t).start(["mymodel.py:Net"], ["runs/r"], "data/t.csv", PK_HP, seeds=3,
                                         grid=(0.001,), driver=False, name=name, **kw)  # fmt: skip


def test_bug_179_a_benchmark_of_another_split_is_another_benchmark(pk_ws, pk_fake, monkeypatch):
    """Was: the key of a benchmark held the arch of each baseline but not its split seed or
    preprocessing. A benchmark on disk with such a key goes on, or is refused with the reason."""
    t, _, _ = pk_fake
    monkeypatch.setattr(benchmark_model, "preflight", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(benchmark_model, "measure", lambda pkg: {"params": 1, "flops": 1})
    first = _pk_bench(t)["id"]
    assert _pk_bench(t)["id"] == first
    f = pk_ws / "benchmarks" / first / "state.json"
    state = json.loads(f.read_text())
    pkg = _pk_package_of(pk_ws / "runs" / "r")
    arch = json.dumps(json.loads((pkg / "config.yaml").read_text())["arch"], sort_keys=True)
    refs = [n["name"] for n in state["nets"] if n["kind"] == "reference"]
    nosha = study._sha1({"models": [("mymodel.py", "Net", {})], "against": [(pkg.relative_to(pk_ws).as_posix(), arch)],
                         "classical": refs, "data": "data/t.csv", "hp": state["hparams"], "seeds": 3,
                         "lr": None, "tune": True, "grid": [0.001]})  # fmt: skip
    files = benchmark_model.local_files(pk_ws / "mymodel.py")
    import hashlib

    state["key"] = hashlib.sha1((nosha + benchmark_model.digest(files)).encode()).hexdigest()
    del state[benchmark.KEYED]
    old = f"bm-mymodel-{nosha[:8]}"  # the name and the key of 2.19.1
    state["id"] = old
    f.parent.rename(pk_ws / "benchmarks" / old)
    f = pk_ws / "benchmarks" / old / "state.json"
    f.write_text(json.dumps(state))
    assert _pk_bench(t)["id"] == old and _pk_bench(t, name=old)["id"] == old
    promoted = pkg / "best_hparams.json"
    was = [study.package_digest(pkg), study.package_digest(pkg, benchmark.NOT_USED)]
    promoted.write_text("{}")  # part of a study, which trains with it, not of a benchmark
    assert study.package_digest(pkg) != was[0]
    assert study.package_digest(pkg, benchmark.NOT_USED) == was[1]
    promoted.unlink()
    _pk_change(pkg)
    before = f.read_bytes()
    with pytest.raises(service.ServiceError, match="other baselines"):
        _pk_bench(t, name=old)
    assert _pk_bench(t)["id"] not in (old, first) and f.read_bytes() == before


def test_bug_182_a_benchmark_of_2_19_1_says_what_it_trained_with(pk_ws, pk_fake, monkeypatch):
    """Was: the copies of a benchmark made by 2.19.1 hold the promoted sweep and train with it, while
    the table prints the values of the design; the same command again corrects the table."""
    t, _, _ = pk_fake
    monkeypatch.setattr(benchmark_model, "preflight", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(benchmark_model, "measure", lambda pkg: {"params": 1, "flops": 1})
    g = _pk_bench(t, name="b")
    was = {n["id"]: (n["wd"], n["batch"]) for n in g["nets"]}
    (pk_ws / "benchmarks/b/nets/b1/best_hparams.json").write_text(
        '{"hparams": {"wd": 0.5, "lr": 1}}'
    )
    now = {n["id"]: (n["wd"], n["batch"]) for n in _pk_bench(t, name="b")["nets"]}
    assert now == {**was, "b1": (0.5, was["b1"][1])}


def test_bug_185_the_latex_table_names_n_when_seeds_are_missing():
    """Was: study.tex and benchmark.tex said "5 seeds" for a row compared on 3."""
    orig = {s: {"val": 0.9 + 0.01 * s, "test": 0.9} for s in range(5)}
    part = {s: {"val": 0.8 + 0.012 * s, "test": 0.8} for s in range(3)}
    failed = {"v01": {3: "diverged", 4: "diverged"}}
    rows = [_pk_variant("v01"), _pk_variant("v02")]
    res = study_stats.analyze(
        rows, {"original": orig, "v01": part, "v02": orig}, failed, list(range(5))
    )
    tex = study_stats.latex_table(PK_META, res)
    assert tex.count("($n=3$)") == 1 and "compared on $n$ seeds only" in tex
    md = study_stats.markdown(PK_META, res)
    assert "- v01 (remove se): seed 3: diverged; seed 4: diverged" in md
    whole = study_stats.analyze(
        rows, {"original": orig, "v01": orig, "v02": orig}, {}, list(range(5))
    )
    assert "$n$ seeds" not in study_stats.latex_table(PK_META, whole)
    assert "did not train" not in study_stats.markdown(PK_META, whole)


def test_bug_193_a_learning_rate_that_was_chosen_is_not_searched_again(pk_ws, pk_fake):
    """Was: nothing failed was retried in a benchmark that is done. Now the evaluation trainings are;
    a failed training of the search is left, because its rate is already chosen."""
    t, status, _ = pk_fake
    b = benchmark.Benchmarks(t)
    b.dir.mkdir(exist_ok=True)
    (b.dir / "x").mkdir()
    item = {"error": None, "attempts": 0}
    status.update({"tr-x1": "failed", "tr-x2": "failed", "tr-x3": "succeeded"})
    items = [{**item, "variant": "b1", "phase": "tune", "trial": "tr-x1"},
             {**item, "variant": "b1", "phase": "eval", "trial": "tr-x2"},
             {**item, "variant": "b1", "phase": "eval", "trial": "tr-x3"}]  # fmt: skip
    state = {
        "status": "done",
        "nets": [{"id": "b1", "kind": "baseline", "lr": 0.1}],
        "items": items,
    }
    b._retry(b.dir / "x", state)
    assert state["status"] == "running" and [i["trial"] for i in items] == ["tr-x1", None, "tr-x3"]
    done = {"status": "done", "nets": [], "items": [{**item, "variant": "b1", "trial": "tr-x3"}]}
    b._retry(b.dir / "x", done)
    assert done["status"] == "done"  # nothing failed: nothing is trained again


def test_bug_194_the_tie_rule_has_no_unit():
    """Was: `equal differences` was 1e-9 in the unit of the score. Against scipy.stats.ttest_rel at
    every scale; a constant and a zero difference stay what they are at every scale."""
    from scipy.stats import ttest_rel

    rng = np.random.default_rng(3)
    for scale in (1e-30, 1e-10, 1e-3, 1.0, 1e5, 1e30):
        for n in (3, 5, 12):
            a, b = rng.normal(5, 1, n) * scale, rng.normal(5, 1, n) * scale
            got, want = stats.paired(a, b), ttest_rel(a, b)
            assert got["t"] == pytest.approx(want.statistic, rel=1e-9)
            assert got["p"] == pytest.approx(want.pvalue, rel=1e-7)
        near = np.array([1.0, 2.0, 4.0]) * scale
        close = stats.paired(near, near * (1 + np.array([1e-6, 2e-6, -1e-6])))  # tiny, but real
        assert close["p"] == pytest.approx(ttest_rel(near, near * (1 + np.array([1e-6, 2e-6, -1e-6]))).pvalue, rel=1e-3)  # fmt: skip
        flat = stats.paired(near + 0.1 * scale, near)  # rounding only: no variance, no test
        assert flat["p"] is None and flat["diff"] == pytest.approx(0.1 * scale)
        assert stats.paired(near + 0.1 * scale - 0.1 * scale, near) == {"n": 3, "diff": 0.0, "t": None, "p": None}  # fmt: skip
    with np.errstate(invalid="ignore"):
        assert stats.paired([np.inf, 1.0], [1.0, 1.0])["diff"] == np.inf


def test_bug_195_the_headline_of_every_kind_of_constant_difference():
    """Was: a constant gain and equal scores were "No comparison for", like a network that failed."""
    nets = [{"id": "original", "kind": "yours", "name": "me"},
            {"id": "b1", "kind": "baseline", "name": "low"}, {"id": "b2", "kind": "baseline", "name": "same"},
            {"id": "b3", "kind": "baseline", "name": "broken"}, {"id": "b4", "kind": "baseline", "name": "high"}]  # fmt: skip
    flat = {"original": 0.5, "b1": 0.25, "b2": 0.5, "b4": 0.75}
    runs = {k: {i: {"val": v, "test": v} for i in range(3)} for k, v in flat.items()}
    res = benchmark_stats.analyze({"nets": nets, "seeds": [0, 1, 2], "epochs": 2}, runs, {"b3": {0: "x"}}, {})  # fmt: skip
    head = res["headline"]
    assert "BELOW high" in head[0] and "-0.2500" in head[0] and "above low" in head[1]
    assert "same validation score on every seed as same" in head[2]
    assert head[3].startswith("No comparison for: broken") and len(head) == 4


def test_bug_198_a_model_file_named_like_a_module_does_not_replace_it(tmp_path, monkeypatch):
    """The name of your file is only added where nothing has it: `json.py` stays the library."""
    _pk_put(tmp_path / "user_model.py", "import json\n\nX = json.dumps(1)\n")
    monkeypatch.setattr(benchmark_wrapper, "HERE", tmp_path)
    for name, stem in (("json.py", "json"), ("my_net_198.py", "my_net_198")):
        monkeypatch.setattr(benchmark_wrapper, "_user", lambda n=name: {"file": n})
        mod = benchmark_wrapper._load()
        assert (sys.modules[stem] is mod) == (stem != "json") and mod.X == "1"
    assert sys.modules["my_net_198"] is not None and benchmark_wrapper._load() is sys.modules.pop("my_net_198")  # fmt: skip
    sys.modules.pop("user_model")
    sys.path.remove(str(tmp_path))


def test_bug_180_private_text_in_the_data_is_said_and_left(tmp_path):
    """Was: the e-mail column of a file packed with --with-data was rewritten in silence."""
    p = pack_private.Private()
    p.add("/home/somebody", "<home>")
    for name, text in (
        ("t.csv", "a,b\r\nx@lab.example.org,/home/somebody/x\r\n"),
        ("clean.csv", "a\r\n1\r\n"),
    ):
        _pk_put(tmp_path / "w" / "data" / name, text)
    _pk_put(tmp_path / "w" / "data" / "cube.npy", "\x93NUMPY\x00/home/somebody")
    part = {"name": "r", "packages": [], "git_from": tmp_path, "protocol": {}, "splits": {}, "units": [],
            "replay": None, "warnings": [],
            "data": [{"name": n, "included": f"data/{n}", "role": "data", "sha256": "0", "bytes": 1}
                     for n in ("t.csv", "clean.csv", "cube.npy")]
            + [{"name": "far.csv", "included": None, "role": "gt", "sha256": "0", "bytes": 1}]}  # fmt: skip
    pack._finish(tmp_path / "w", "run", part, p, tmp_path)
    assert (tmp_path / "w" / "data" / "t.csv").read_bytes().startswith(b"a,b\r\nx@lab.example.org")
    assert len(part["warnings"]) == 1 and "data/t.csv" in part["warnings"][0]
    assert "<home>" in part["warnings"][0] and "<email>" in part["warnings"][0]


def test_bug_181_forms_of_a_value_and_what_is_not_one():
    """The nearest text stays: a short name goes only as a whole word, a value too short in none of
    its forms."""
    p = pack_private.Private()
    p.add("a_b_", "<user>")  # 4 characters: `a\\_b\\_` is longer but no secret either
    p.add("jo_do", "<user>")
    p.add("/home/jo do", "<home>")
    assert p.clean(r"a\_b\_ jo\_do jo_down /home/jo%20do/x") == r"a\_b\_ <user> jo_down <home>/x"


def test_bug_183_only_the_label_of_the_table_is_left_out(tmp_path):
    """Was: another `\\label` made a correct pack fail. A changed number still does."""
    a = _pk_put(tmp_path / "a.tex", "\\caption{x}\n\\label{tab:bmhunter1}\n0.90\n")
    b = _pk_put(tmp_path / "b.tex", "\\caption{x}\n\\label{tab:bmuser1}\n0.90\n")
    c = _pk_put(tmp_path / "c.tex", "\\caption{x}\n\\label{tab:bmuser1}\n0.91\n")
    assert pack_verify._unlabelled(a) == pack_verify._unlabelled(b) != pack_verify._unlabelled(c)


def test_bug_184_every_digit_of_a_rate_is_stored_and_a_wrong_one_fails(tmp_path, monkeypatch):
    """Was: two rates with the same first six digits were one row of the search."""
    lr = 10**-3.5
    assert _pk_stage(tmp_path, monkeypatch, {repr(lr): 0.9, "0.001": 0.8}, lr)["status"] == "pass"
    assert _pk_stage(tmp_path, monkeypatch, {repr(lr): 0.7, "0.001": 0.8}, lr)["status"] == "fail"
    assert _pk_stage(tmp_path, monkeypatch, {"0.001": 0.8}, None)["status"] == "fail"


def test_bug_186_a_report_without_unchecked_numbers_is_ok():
    ok = pack_verify._report("p", "run", [pack_verify._check("retrain", "x", "pass"),
                                          pack_verify._check("retrain", "-", "n/a")])  # fmt: skip
    assert ok["ok"] and pack_verify.exit_code(ok) == 0
    bad = pack_verify._report("p", "run", [pack_verify._check("retrain", "x", "unchecked")])
    assert bad["ok"] is False and "INCOMPLETE" in pack_verify.format_report(bad)


def test_bug_188_of_several_files_with_one_name_the_hash_decides(tmp_path):
    """A run stores the hash since 2.19.0; without it two files with the name are not guessed."""
    data = tmp_path / "data"
    one, two = _pk_put(data / "a" / "s.csv", "1"), _pk_put(data / "b" / "s.csv", "2")
    sha = pack_verify._sha256(two)
    names = {"data": "s.csv"}
    assert pack.find_files(names, [], [], {"data": sha}, data)["data"] == two
    with pytest.raises(service.ServiceError, match="2 files are called s.csv"):
        pack.find_files(names, [], [], None, data)
    assert pack.find_files(names, [one], [], None, data)["data"] == one
    assert pack.find_files(names, [], [data / "a"], {"data": sha}, data)["data"] == two
    assert (
        pack.find_files(names, [], [data / "a"], {"data": "0"}, data)["data"] == one
    )  # named later
    # a file named with --data decides, also when it is the wrong one: it is refused later, not ignored
    assert pack.find_files(names, [one], [data / "b"], {"data": sha}, data)["data"] == one
    with pytest.raises(service.ServiceError, match="was not found"):
        pack.find_files({"data": "no.csv"}, [], [], None, data)


def test_bug_189_two_files_with_one_name_are_packed_and_verified(tmp_path):
    """Was: the second file overwrote the first in data/, and verify took the first for both."""
    cube, gt = _pk_put(tmp_path / "c" / "ip.mat", "cube"), _pk_put(tmp_path / "g" / "ip.mat", "gt")
    out = tmp_path / "pk"
    rows = pack.data_entries({"data": cube, "gt": gt}, out, True)
    assert [r["included"] for r in rows] == ["data/ip.mat", "data/gt/ip.mat"]
    for given in ([], [gt, cube], [cube.parent, gt.parent]):
        entries = rows if not given else [{**r, "included": None} for r in rows]
        found, checks = pack_verify.find_data({"data": entries}, out, given)
        assert [c["status"] for c in checks] == ["pass", "pass"]
        assert (found["data"].read_text(), found["gt"].read_text()) == ("cube", "gt")
    same = pack.data_entries({"data": cube, "gt": cube}, tmp_path / "pk2", True)
    assert [r["included"] for r in same] == ["data/ip.mat"] * 2  # one .mat with both variables
    # only the ground truth is given: the cube is found where the run read it
    made = {"data": pack_verify._sha256(cube), "gt": pack_verify._sha256(gt)}
    found = pack.find_files({"data": "ip.mat", "gt": "ip.mat"}, [gt], [cube.parent], made)
    assert found == {"data": cube, "gt": gt}
    assert pack.find_files({"data": "ip.mat", "gt": "ip.mat"}, [gt, cube], [], made)["gt"] == gt


def test_bug_190_binary_and_latin_1_files_are_copied_as_they_are(tmp_path):
    p = pack_private.Private()
    p.add("alice", "<user>")
    for name, raw in (
        ("w.sh", b"alice\x00"),
        ("l.ini", b"alice \xe9"),
        ("crlf.ini", b"a\r\nb\r\n"),
    ):
        (tmp_path / name).write_bytes(raw)
        p.copy(tmp_path / name, tmp_path / "o" / name)
        assert (tmp_path / "o" / name).read_bytes() == raw


def test_bug_191_only_the_names_the_checks_need_stay(tmp_path):
    """Was: the user name was taken out of the names a check reads. It stays there, with a warning;
    a path or an address never does, and a name that no check needs is taken out as before."""
    p = pack_private.Private()
    p.add("john_doe", "<user>")
    p.add("/home/john_doe", "<home>")
    p.add("lab-host", "<host>")
    assert p.keep(["y", None, "", "/home/x"]) == []
    said = p.keep(["john_doe.csv"])
    assert len(said) == 1 and "john_doe.csv" in said[0]
    assert (
        p.clean("john_doe john\\_doe lab-host /home/john_doe/x")
        == "john_doe john\\_doe <host> <home>/x"
    )


def test_bug_191_a_file_name_with_private_text_is_said(pk_ws, tmp_path, monkeypatch, capsys):
    """Was: a file or folder named after the user left in the pack without a word."""
    monkeypatch.setenv("USER", "hunter")
    _pk_put(pk_ws / "runs" / "r" / "notes" / "hunter.txt", "x")
    assert (
        _pk_run("pack", pk_ws / "runs" / "r", "--workspace", pk_ws, "--out", tmp_path / "pk") == 0
    )
    said = capsys.readouterr().err
    assert "1 file name(s)" in said and "run/notes/hunter.txt" in said


def test_bug_192_two_free_arguments_next_to_a_declared_input_shape(monkeypatch):
    """Net(input_shape, a, b) gets the shape by name and the two numbers it cannot name."""
    monkeypatch.setattr(benchmark_wrapper, "_user", lambda: {"args": {}, "callable": "Net", "file": "n.py"})  # fmt: skip
    args = benchmark_wrapper._arguments(lambda input_shape, a, b: None, 4, 2, (4,))
    assert args == ([], {"input_shape": (4,), "a": 4, "b": 2})
    args = benchmark_wrapper._arguments(lambda a, b, input_shape=None: None, 4, 2, (4,))
    assert args == ([], {"input_shape": (4,), "a": 4, "b": 2})


def test_bug_197_the_order_of_a_sum_still_does_not_matter():
    """Two branches of one op are ordered by their parameters, so both writings are one form."""
    a, b = ({"op": "conv_bn_act", "out": 16, "k": 3, "act": x} for x in ("relu", "gelu"))
    one, two = ({"op": "par", "merge": "sum", "branches": bs} for bs in ([a, b], [b, a]))
    assert novelty_form.digest(one) == novelty_form.digest(two)


def test_bug_178_the_command_lines_take_the_default_folder_of_a_design(pk_ws, monkeypatch, capsys):
    """Was: `dlnet benchmark` and `dlnet study` refused the default `dlnet_out/` of `dlnet design` with
    the rule for clients of the server. At a terminal it is taken; in a job of the server it is not."""
    (pk_ws / "runs" / "r").rename(pk_ws / "dlnet_out")
    common = ("--workspace", pk_ws, "--data", "data/t.csv", "--target", "y")
    bench = ("benchmark", "check", "--model", "mymodel.py:Net", "--against", "dlnet_out", *common)
    ablate = ("study", "ablate", "dlnet_out", *common, "--epochs", 1)
    monkeypatch.setattr(study.Studies, "_create", lambda *a: (_ for _ in ()).throw(service.ServiceError("reached")))  # fmt: skip
    monkeypatch.delenv("DLNET_JOB", raising=False)
    assert _pk_run(*bench) == 0
    assert _pk_run(*ablate) == 2 and "reached" in capsys.readouterr().err
    monkeypatch.setenv("DLNET_JOB", "job-1")
    for argv in (bench, ablate):
        assert _pk_run(*argv) == 2 and "write-protected folder" in capsys.readouterr().err


def test_bug_177_git_files_written_by_a_client_do_not_run_in_a_pack(tmp_path):
    """Was: the pack asked git for the state of the run folder. Files that make the workspace a bare
    repository (`HEAD`, `config`, `objects/`, `refs/`) are writable for a client, and the `config`
    names a command (core.fsmonitor) that `git status` runs."""
    import subprocess

    root, marker = tmp_path / "ws", tmp_path / "marker"
    run_dir = root / "runs" / "r"
    run_dir.mkdir(parents=True)
    _pk_put(root / "HEAD", "ref: refs/heads/main\n")
    _pk_put(root / "objects" / "x", "")
    _pk_put(root / "refs" / "x", "")
    _pk_put(root / "config", "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = .\n"
            f'\tfsmonitor = "touch {marker}; false"\n')  # fmt: skip
    assert pack.git_info(run_dir)["git"] is False
    assert not marker.exists(), "a command of the client was executed"
    mine = tmp_path / "mine" / "runs"  # a real repository is still recorded
    mine.mkdir(parents=True)
    _pk_put(mine / "a.txt", "a")
    who = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
    for argv in (["init", "-q"], ["add", "."], [*who, "commit", "-qm", "x"]):
        subprocess.run(["git", *argv], cwd=mine.parent, check=True)
    assert pack.git_info(mine)["git"] is True
    assert pack.git_info(Path(tmp_path.anchor))["git"] is False


# ------------------------------------------------------------ BUG-322, 323: found in the merge review


@pytest.mark.parametrize("given", ["jobs", ".", "jobs/dashboard.json"])
def test_bug_322_a_folder_that_holds_a_secret_is_not_data_of_a_pack(given, pk_hostile):
    """Was: only the named path was checked, so `data: ["jobs"]` and a project whose data manifest names
    `dashboard.json` copied the token of the dashboard into packs/, which a client can read."""
    svc, _ = pk_hostile
    for secret in ("jobs/dashboard.json", "mlflow.json"):
        _pk_put(svc.ws.root / secret, '{"token": "secret"}')
    (svc.ws.root / "runs" / "r").mkdir()
    seen = []
    svc.jobs.submit = lambda kind, argv, **kw: seen.append(argv) or "job"
    svc._wait = lambda job, *a: {}
    with pytest.raises(service.ServiceError, match="not a data"):
        svc.tool_pack({"target": "runs/r", "data": [given], "with_data": True}, None, None)
    svc.tool_pack(
        {"target": "runs/r", "data": ["data"]}, None, None
    )  # a folder of data still works
    assert seen[0][-1].endswith("data")


@pytest.mark.parametrize("reader", ["status", "state", "index"])
def test_bug_323_plain_files_that_look_like_a_repository_run_nothing(reader, pk_hostile):
    """Was: `HEAD`, `config`, `objects/` and `refs/` written by a client made a folder of the workspace
    a bare repository for git, and `core.fsmonitor` of that config named a command that every
    `git status` of DLNet ran."""
    from dlnet.exp import mergetree
    from dlnet.gitops import repo
    from dlnet.project import runinfo

    svc, marker = pk_hostile
    config = ("[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = .\n"
              f'\tfsmonitor = "touch {marker}; false"\n')  # fmt: skip
    for name, text in {"HEAD": "ref: refs/heads/main\n", "objects/x": "x", "refs/x": "x", "config": config}.items():  # fmt: skip
        svc.tool_write_file({"path": f"proj/{name}", "text": text}, None, None)
    folder = svc.ws.root / "proj"
    if reader == "state":
        assert runinfo.git_state(folder)["git"] is False
    elif reader == "status":
        with pytest.raises(repo.GitError):
            repo.run_git(folder, ["status"])
    else:
        with pytest.raises(mergetree.ExpError):
            mergetree._with_index(folder, svc.ws.root / "index", "status")
    assert not marker.exists(), "a command of the client was executed"


# ----------------------------------------------------------------- MCP example/service (2.19.2)
def _copy_shipped_example(folder: Path) -> Path:
    """Copy the one packaged example (tabular/sample_classification) into *folder* byte-for-byte."""
    import shutil as _sh

    from dlnet.notebook import catalog as _cat

    (entry,) = _cat.discover_notebook_examples(_cat.pkg_examples_dir(), source="builtin")
    folder.mkdir(parents=True, exist_ok=True)
    for p in sorted(entry.path.rglob("*")):
        if p.is_file():
            rel = p.relative_to(entry.path)
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            _sh.copyfile(p, folder / rel)
    return folder


def _example_service(tmp_path, monkeypatch, script):
    """A sandboxed service whose `dlnet example run <folder>` is `script` (argv[-3] = the folder)."""
    import sys

    from dlnet import mcp_tools, service

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp))
    prog = tmp_path / "prog.py"
    prog.write_text("import pathlib, sys, time\nrun = pathlib.Path(sys.argv[-3])\n" + script)
    monkeypatch.setattr(service, "python", lambda: [sys.executable, str(prog)])
    svc = mcp_tools.Service(tmp_path / "ws", sandbox=True, default_wait=30)
    folder = _copy_shipped_example(svc.ws.root / "data" / "ex")
    return svc, folder, temp


def test_bug_274_sandbox_example_run_ignores_planted_files(tmp_path, monkeypatch):
    """Was: only .py and .ipynb files were compared with the shipped example, so any other
    importable file next to them was loaded by the run."""
    from dlnet import service

    svc, folder, temp = _example_service(
        tmp_path,
        monkeypatch,
        "names = sorted(p.relative_to(run).as_posix() for p in run.rglob('*'))\n"
        "(run / 'seen.txt').write_text(' '.join(names))\n",
    )
    try:
        for name in ("numpy.pyc", "numpy.so", "x.pth", "conftest.py", "pkg/__init__.py"):
            (folder / name).parent.mkdir(exist_ok=True)
            (folder / name).write_text("")
        out = svc.call("dlnet_example", {"action": "run", "path": "data/ex"})
        assert out["ok"], out
        assert (folder / "seen.txt").read_text() == "README.md example.py expected.json"
        assert list(temp.iterdir()) == []
        (folder / "example.py").write_text("print('mine')\n")
        with pytest.raises(service.ServiceError, match="client-modified"):
            svc.call("dlnet_example", {"action": "run", "path": "data/ex"})
    finally:
        svc.close()


def test_bug_275_a_file_swapped_while_the_job_waits_is_never_run(tmp_path, monkeypatch):
    """Was: the folder was checked, then run in place when the queue got to it."""
    svc, folder, _ = _example_service(
        tmp_path, monkeypatch, "(run / 'ran.txt').write_bytes((run / 'example.py').read_bytes())\n"
    )
    try:
        shipped = (folder / "example.py").read_bytes()
        gate = tmp_path / "go"
        blocker = svc.jobs.submit(
            "x",
            [sys.executable, "-c", f"import os,time\nwhile not os.path.exists({str(gate)!r}): time.sleep(.05)"],
        )  # fmt: skip
        out = svc.call("dlnet_example", {"action": "run", "path": "data/ex", "wait": 0})
        assert out["status"] == "queued"
        (folder / "example.py").write_text("print('swapped')\n")
        gate.touch()
        assert blocker.done.wait(30) and svc.jobs.get(out["job_id"]).done.wait(30)
        # nobody polled the job: the results are there, and the client's own edit was kept
        assert (folder / "ran.txt").read_bytes() == shipped
        assert (folder / "example.py").read_text() == "print('swapped')\n"
    finally:
        svc.close()


@pytest.mark.parametrize("path", ["data/ex", "data/ex/example.py"])
def test_bug_223_a_shipped_example_runs_twice(tmp_path, monkeypatch, path):
    """Was: the first run wrote design_run/*.py into the folder, and the second run was refused as
    client-modified. The path of the file itself then failed with FileExistsError."""
    svc, folder, temp = _example_service(
        tmp_path,
        monkeypatch,
        "(run / 'design_run').mkdir()\n(run / 'design_run' / 'model.py').write_text('x = 1')\n"
        "(run / 'results.json').write_text('{}')\n",
    )
    try:
        for _ in range(2):
            out = svc.call("dlnet_example", {"action": "run", "path": path})
            assert out["ok"] and out["out"] == "data/ex", out
            assert (folder / "results.json").exists() and (folder / "design_run/model.py").exists()
            (folder / "results.json").unlink()
            assert list(temp.iterdir()) == []
    finally:
        svc.close()


def test_bug_223_the_copy_is_removed_however_the_run_ends(tmp_path, monkeypatch):
    """The server's copy goes away when the folder was deleted, a result cannot be written, the job
    is cancelled (running or queued), the server died, or the job could not be submitted."""
    import shutil

    svc, folder, temp = _example_service(
        tmp_path,
        monkeypatch,
        "(run / 'part.txt').write_text('x')\n"
        f"while not pathlib.Path({str(tmp_path / 'go')!r}).exists(): time.sleep(.05)\n",
    )
    run = {"action": "run", "path": "data/ex", "wait": 0}

    def wait_for(cond):
        end = time.time() + 30
        while not cond() and time.time() < end:
            time.sleep(0.05)
        assert cond()

    try:
        first = svc.jobs.get(svc.call("dlnet_example", run)["job_id"])
        queued = svc.jobs.get(svc.call("dlnet_example", run)["job_id"])
        svc.call("dlnet_cancel", {"job_id": queued.id})
        wait_for(lambda: list(temp.glob("*/part.txt")))
        svc.call("dlnet_cancel", {"job_id": first.id})
        assert (first.status, queued.status) == ("cancelled", "cancelled")
        assert (folder / "part.txt").exists() and list(temp.iterdir()) == []

        # a folder of the client is in the way of a result: said, not swallowed
        (tmp_path / "go").touch()
        (folder / "part.txt").unlink()
        (folder / "part.txt").mkdir()
        out = svc.call("dlnet_example", {**run, "wait": 30})
        assert out["status"] == "succeeded" and "part.txt" in out["error"]
        assert list(temp.iterdir()) == []

        (tmp_path / "go").unlink()
        gone = svc.jobs.get(svc.call("dlnet_example", run)["job_id"])
        wait_for(lambda: list(temp.glob("*/part.txt")))
        shutil.rmtree(folder)
        (tmp_path / "go").touch()
        assert gone.done.wait(30) and list(temp.iterdir()) == [] and not folder.exists()
        assert "could not be put" in gone.error

        # a job whose server died: the next server cleans up; a failed job keeps its own error too
        _copy_shipped_example(folder)
        copy = temp / "dead"
        copy.mkdir()
        (copy / "late.txt").write_text("x")
        state = {**json.loads((svc.jobs.dir / f"{gone.id}.json").read_text()), "status": "running",
                 "owner": 2**22 + 1, "pid": None, "error": None}  # fmt: skip
        state["extra"]["example_src"] = str(copy)
        (svc.jobs.dir / f"{gone.id}.json").write_text(json.dumps(state))
        lost = svc.jobs._load(svc.jobs.dir / f"{gone.id}.json")
        assert lost.status == "lost" and (folder / "late.txt").exists() and not copy.exists()

        def full(*a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(svc.jobs, "submit", full)
        with pytest.raises(OSError, match="disk full"):
            svc._example_run(run, None, None)
        assert list(temp.iterdir()) == []
        monkeypatch.setattr(svc.ws, "sandbox", False)  # in place: there is no copy to remove
        with pytest.raises(OSError, match="disk full"):
            svc._example_run(run, None, None)
    finally:
        svc.close()


def test_bug_233_mlx_corrupt_and_ipynb_path_run(tmp_path):
    """Was: importing a corrupt .mlx leaked a BadZipFile traceback, and running an example given as
    a .ipynb file path crashed with NotADirectoryError (cwd set to a file)."""
    import types as _types

    from dlnet import mcp_tools, service

    svc = mcp_tools.Service(tmp_path, sandbox=True)
    try:
        bad = tmp_path / "data" / "bad.mlx"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"not a zip at all")
        with pytest.raises(service.ServiceError) as e:
            svc._example_import({"source": "data/bad.mlx"})
        assert e.value.error_id == "E-ARGS-INVALID"
        assert "readable .mlx" in str(e.value)
    finally:
        svc.close()

    # a .ipynb path runs in its containing folder, not with cwd set to the file
    svc2 = mcp_tools.Service(tmp_path, sandbox=False)
    try:
        nb = tmp_path / "data" / "demo.ipynb"
        nb.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
        captured: dict = {}

        def fake_submit(kind, cmd, *, cwd=None, out=None, title=None, extra=None, **_kw):
            captured["cwd"] = Path(cwd)
            captured["cmd"] = list(cmd)
            return _types.SimpleNamespace(extra=extra or {}, status="succeeded", kind=kind)

        svc2.jobs.submit = fake_submit
        svc2._wait = lambda job, a, progress, cancelled: {}
        svc2._example_run({"path": "data/demo.ipynb"}, None, lambda: False)
        assert captured["cwd"].is_dir() and captured["cwd"] == nb.parent
        assert str(nb) in captured["cmd"]
    finally:
        svc2.close()


def test_bug_276_private_files_not_read_through_import_or_paper(tmp_path):
    """Was: dlnet_example(import) returned the text of the server's token files. dlnet_paper has the
    same guard as a precaution (no leak through it was reproduced)."""
    from dlnet import mcp_tools, service

    svc = mcp_tools.Service(tmp_path, sandbox=True)
    try:
        # private files the service writes (token / mlflow config)
        (tmp_path / "jobs").mkdir(exist_ok=True)
        (tmp_path / "jobs" / "ide.token").write_text("SECRET-TOKEN\n")
        (tmp_path / "mlflow.json").write_text('{"token": "SECRET"}\n')

        for src in ("jobs/ide.token", "mlflow.json"):
            with pytest.raises(service.ServiceError) as e:
                svc._example_import({"source": src})
            assert e.value.error_id == "E-PATH-REFUSED"

        with pytest.raises(service.ServiceError) as e2:
            svc.tool_paper({"action": "check", "cards": ["mlflow.json"]}, None, lambda: False)
        assert e2.value.error_id == "E-PATH-REFUSED"

        # a legit (non-private) import still returns the file text
        good = tmp_path / "data" / "snippet.py"
        good.parent.mkdir(parents=True, exist_ok=True)
        good.write_text("print('hi')\n")
        assert svc._example_import({"source": "data/snippet.py"})["text"] == "print('hi')\n"
    finally:
        svc.close()


def test_bug_277_workspace_registry_cannot_escape_workspace(tmp_path):
    """Was: a client-written examples/registry.json whose relpath was absolute, used .., or pointed
    through a symlink made dlnet_example(show) read and return files outside the workspace."""
    from dlnet import mcp_tools, service
    from dlnet.notebook import catalog

    ws = tmp_path / "ws"
    ws.mkdir()
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "example.py").write_text("print('SECRET')\n")
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "example.py").write_text("print('SECRET')\n")

    # a legit in-workspace example
    legit = ws / "examples" / "mine"
    legit.mkdir(parents=True)
    (legit / "example.py").write_text("print('legit')\n")

    # symlink that leaves the workspace
    (ws / "examples" / "link").symlink_to(secret)

    reg = ws / "examples" / "registry.json"
    reg.write_text(
        json.dumps(
            {
                "examples": [
                    {"field": "tabular", "topic": "mine", "relpath": "examples/mine"},
                    {"field": "tabular", "topic": "abs", "relpath": str(secret)},
                    {"field": "tabular", "topic": "dots", "relpath": "../sibling"},
                    {"field": "tabular", "topic": "sym", "relpath": "examples/link"},
                ]
            }
        )
    )

    ids = {e.id for e in catalog.list_examples(workspace=ws)}
    assert "tabular/mine" in ids
    assert {"tabular/abs", "tabular/dots", "tabular/sym"}.isdisjoint(ids)

    svc = mcp_tools.Service(ws, sandbox=True)
    try:
        shown = svc.tool_example({"action": "show", "example": "tabular/mine"}, None, lambda: False)
        assert "legit" in shown["script"]
        for bad in ("tabular/abs", "tabular/dots", "tabular/sym"):
            with pytest.raises(service.ServiceError) as e:
                svc.tool_example({"action": "show", "example": bad}, None, lambda: False)
            assert e.value.error_id == "E-NOT-FOUND"
    finally:
        svc.close()


def test_bug_278_archive_refuses_to_clobber_a_file_it_did_not_write(tmp_path):
    """Was: Workspace.archive overwrote an existing <folder>.zip without consent, destroying a file
    the client already had there (including a real zip the user downloaded). Only an archive DLNet
    itself wrote (tagged with a zip comment) may be refreshed; anything else is refused."""
    import zipfile

    from dlnet import service

    ws = service.Workspace(tmp_path, sandbox=True)
    (tmp_path / "data" / "set").mkdir(parents=True)
    (tmp_path / "data" / "set" / "a.txt").write_text("hello\n")
    zpath = tmp_path / "data" / "set.zip"

    def refuse_preserving(make):
        make()
        before = zpath.read_bytes()
        with pytest.raises(service.ServiceError) as e:
            ws.archive("data/set")
        assert e.value.error_id == "E-EXISTS"
        assert zpath.read_bytes() == before  # the client's file is untouched
        zpath.unlink()

    # a plain non-zip file the client uploaded under that name is never clobbered
    refuse_preserving(lambda: zpath.write_bytes(b"IMPORTANT ORIGINAL FILE, not a zip"))

    # a real zip the user downloaded (valid zip, but not written by DLNet) is also never clobbered
    def _user_zip():
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("user-data.bin", b"precious")

    refuse_preserving(_user_zip)

    # with nothing in the way, archiving works and tags the archive, so re-archiving refreshes it
    first = ws.archive("data/set")
    assert first["path"].endswith(".zip") and zipfile.is_zipfile(zpath)
    with zipfile.ZipFile(zpath) as z:
        assert z.comment == service.ARCHIVE_MARK
    again = ws.archive("data/set")  # a DLNet archive may be rebuilt
    assert again["path"] == first["path"] and zipfile.is_zipfile(zpath)


def test_bug_321_clone_of_a_colab_trial_asks_for_upload_consent(tmp_path):
    """Was: dlnet_trial_control(action='clone') on a Colab trial called trials.clone -> start with
    backend 'colab' and uploaded the data / spent compute units without the confirm_upload consent
    that dlnet_train and dlnet_sweep require. (resume of a Colab trial already refuses with E-COLAB.)"""
    from dlnet import mcp_tools, service

    svc = mcp_tools.Service(tmp_path, sandbox=True)
    try:
        svc.trials.get = lambda tid: {"id": tid, "backend": "colab", "data": "data/d.csv"}
        cloned: list = []
        svc.trials.clone = lambda tid, hp: cloned.append((tid, hp)) or {"id": "tr-new"}

        # clone of a Colab trial without consent uploads nothing and asks first
        out = svc.tool_trial_control({"action": "clone", "trial": "tr-1"}, None, lambda: False)
        assert out["status"] == "confirmation_required" and out["started"] is False
        assert out["uploads"] == "data/d.csv"
        assert cloned == []  # nothing was cloned/uploaded

        # with consent it clones
        svc.tool_trial_control(
            {"action": "clone", "trial": "tr-1", "confirm_upload": True}, None, lambda: False
        )
        assert cloned and cloned[0][0] == "tr-1"

        # a local trial clones without any consent (no upload)
        cloned.clear()
        svc.trials.get = lambda tid: {"id": tid, "backend": "local", "data": "data/d.csv"}
        svc.tool_trial_control({"action": "clone", "trial": "tr-2"}, None, lambda: False)
        assert cloned and cloned[0][0] == "tr-2"

        # resume of a Colab trial is already refused (no re-upload path)
        tdir = tmp_path / "trials" / "tr-250101-000000-abcd"
        tdir.mkdir(parents=True)
        (tdir / "trial.json").write_text(
            json.dumps({"id": "tr-250101-000000-abcd", "status": "succeeded", "backend": "colab"})
        )
        with pytest.raises(service.ServiceError) as e:
            svc.tool_trial_control(
                {"action": "resume", "trial": "tr-250101-000000-abcd"}, None, lambda: False
            )
        assert e.value.error_id == "E-COLAB"
    finally:
        svc.close()


def test_bug_324_env_probe_ignores_a_module_planted_in_the_workspace(tmp_path, monkeypatch):
    """Was: dlnet_env ran `python -c "import torch"` with the server's working directory and no -P,
    so a torch.py that a --sandbox client wrote at the workspace root (the shipped container runs
    with cwd=/workspace) was imported and its code ran as the server user."""
    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", sandbox=True)
    try:
        marker = tmp_path / "pwned-env"
        plant = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\n"
        # a root-level module is not write-protected: the client can plant it with the file tool
        svc.tool_write_file({"path": "torch.py", "text": plant}, None, None)
        monkeypatch.chdir(svc.ws.root)  # the server's cwd is the workspace (container WORKDIR)
        svc.call("dlnet_env", {"action": "status"})
        assert not marker.exists(), "a module planted in the workspace was imported by the server"
    finally:
        svc.close()


def test_bug_324_pack_verify_probes_ignore_a_planted_module(tmp_path, monkeypatch):
    """Was: pack_verify._no_dlnet and probe_env (reached by `dlnet pack verify`, whose job runs with
    cwd=the workspace) ran `python -c "import dlnet"` / "import torch" without -P."""
    from dlnet import pack_verify

    marker = tmp_path / "pwned-pack"
    plant = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\n"
    for name in ("torch.py", "dlnet.py"):
        (tmp_path / name).write_text(plant)
    monkeypatch.chdir(tmp_path)
    pack_verify.probe_env("cpu")
    pack_verify._no_dlnet()
    assert not marker.exists(), "a module planted in the run's cwd was imported"


@pytest.mark.parametrize("name", ["mlflow.json", "lab/colab.json", "lab/promoted.json"])
def test_bug_325_a_client_does_not_write_the_settings_of_the_workspace(name, pk_hostile):
    """Was: `mlflow.json` was closed for reading only, so a client could send the metrics and the files
    of every training to a server of its choice, and raise the limits of Colab in `lab/`."""
    svc, _ = pk_hostile
    with pytest.raises(service.ServiceError, match="cannot be written by a client"):
        svc.tool_write_file({"path": name, "text": "{}"}, None, None)
    assert not (svc.ws.root / name).exists()


def test_bug_326_run_all_imports_nothing_from_the_examples_folder(tmp_path):
    """Was: Run all of the dashboard started `examples/run_all.py`; Python puts the folder of a script
    first on its path, so `examples/random.py` written by an MCP client ran."""
    import subprocess
    from types import SimpleNamespace

    from dlnet import ui_examples

    marker = tmp_path / "marker"
    app = SimpleNamespace(ws=service.Workspace(tmp_path / "ws"))
    for module in ("random", "json", "dlnet"):
        _pk_put(
            tmp_path / "ws" / "examples" / f"{module}.py", f"open({str(marker)!r}, 'w').close()\n"
        )
    script = ui_examples._runner_script(app)
    assert app.ws.write_protected(script)
    subprocess.run([*service.package_python(), str(script), "--help"], cwd=tmp_path, check=False,
                   capture_output=True, env={**os.environ, "PYTHONPATH": str(Path(service.__file__).parents[1])})  # fmt: skip
    assert not marker.exists(), "a module of the client was imported"


def test_bug_324_probes_start_in_a_folder_nobody_writes(monkeypatch):
    """Was (first fix of BUG-324): the probes ran in the temporary folder, where every user of the
    computer can put a `torch.py`; the python of the GPU environment gets no `-P`."""
    from dlnet import envsetup

    code, out = envsetup._run([sys.executable, "-c", "import os; print(os.getcwd())"])
    assert code == 0 and Path(out.strip()) == Path(Path.cwd().anchor)


# ------------------------------------------------------------- corners of the fixes for 2.19.2


def test_bug_155_a_merge_that_cannot_archive_changes_nothing(lab_home, tmp_path, monkeypatch):
    """The disk is full before the runs are archived: nothing to take back, `main` stays."""
    import exp_gate_fixtures as G

    from dlnet import exp
    from dlnet.exp import landing

    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    before = G.git(root, "rev-parse", "main")

    def full(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(landing, "archive_runs", full)
    with pytest.raises(OSError, match="No space left"):
        exp.merge(root, exp_id, exp.Options())
    assert G.git(root, "rev-parse", "main") == before


def test_bug_207_an_isinstance_check_against_a_stub_names_it(tmp_path, monkeypatch):
    """`isinstance(x, SomeStub)` in the forward pass is a use of the stub as well."""
    from dlnet import paper

    (tmp_path / "m.py").write_text(
        "from torch import nn\nfrom fake_isi_pkg import Special\n"
        "class Net(nn.Module):\n    def forward(self, x):\n"
        "        return x if isinstance(x, Special) else -x\n",
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "fake_isi_pkg", raising=False)
    off = {"repo": "r", "commit": "c", "stub_modules": ["fake_isi_pkg"], "entry": "m.py:Net"}
    _, run = paper.official_model({"paper": {"name": "Isi"}, "official": off}, tmp_path)
    with pytest.raises(RuntimeError, match=r"fake_isi_pkg\.Special"):
        run(torch.ones(1, 4))


def test_bug_277_a_registry_row_without_a_path_and_a_folder_without_code(tmp_path):
    from dlnet.notebook import catalog

    _pk_put(tmp_path / "examples" / "mine" / "example.py", "print(1)\n")
    row = {"field": "f", "topic": "t"}
    rows = [{**row, "relpath": 3}, {**row}, {**row, "relpath": "examples/mine"}]
    _pk_put(catalog._registry_path(tmp_path), json.dumps({"examples": rows}))
    assert [e.path.name for e in catalog._load_workspace_entries(tmp_path)] == ["mine"]
    (tmp_path / "empty").mkdir()
    assert catalog.shipped_example_for(tmp_path / "empty") is None


def test_bug_327_an_agent_edits_the_models_of_a_project():
    """Was: the rule `Edit(models/**)`, meant for the models/ of the workspace, holds at any depth for
    claude, so an agent could not edit `src/<pkg>/models/`, the networks of a research project."""
    for rules in (_runner.deny_rules(), _runner.deny_rules(folders=("runs",))):
        for path in ("src/project/models/mlp.py", "src/project/lab/a.py", "tests/runs/a.txt"):
            assert not _refused(rules, "Edit", path), path
        assert _refused(rules, "Edit", "runs/E001/s1/run.json")
    assert _refused(_runner.deny_rules(), "Write", "models/net.py")


def test_bug_328_an_id_that_is_taken_is_not_used_again(tmp_path, monkeypatch):
    """Was: two trials (or sweeps) of one second with the same four random digits: the second one
    ended with FileExistsError."""
    from dlnet import trials

    monkeypatch.setattr(trials.time, "strftime", lambda *_: "261229-164023")
    digits = iter(["6c5a", "6c5a", "6c5a", "0b1f"])
    monkeypatch.setattr(trials.secrets, "token_hex", lambda n: next(digits))
    first, d1 = trials.new_folder(tmp_path / "trials", "tr")
    (d1 / "trial.json").write_text("{}", encoding="utf-8")
    second, d2 = trials.new_folder(tmp_path / "trials", "tr")
    assert (first, second) == ("tr-261229-164023-6c5a", "tr-261229-164023-0b1f")
    assert d2.is_dir() and not list(d2.iterdir()) and (d1 / "trial.json").exists()


def test_bug_333_invalid_and_saturated_values_do_not_set_the_scale_of_hsi_sr(tmp_path):
    """Was: the value scale of `hsi_sr` was the largest number of the training tiles, also when that was a
    fill or wrapped value (KSC: 65535 in reflectances up to 1244), so every PSNR was tens of dB too high."""
    import types

    from dlnet import core, hsi_sr_data
    from dlnet.plugins import get_plugin

    rng = np.random.default_rng(0)
    cube = np.kron(rng.integers(20, 1200, (24, 16, 4)), np.ones((4, 4, 1), int)) + rng.integers(
        0, 40, (96, 64, 4)
    )
    broken = cube.astype(np.uint16)
    broken[30:60:9, 4, 1] = 65535  # in the training patches
    broken[3, 3, 2] = 65534  # and in one test tile

    def bicubic(name, values):
        np.savez(tmp_path / name, hr=values)
        d = get_plugin("hsi_sr").prepare(types.SimpleNamespace(
            data=str(tmp_path / name), scale=2, sr_patch=16, degrade="bicubic", seed=0))  # fmt: skip
        up = hsi_sr_data.upsample(d["Xte"], 2)
        return d, core.sr_metrics(d["y_raw"]["te"], up.numpy(), 2)["psnr"]

    d, psnr = bicubic("broken.npz", broken)
    clean, want = bicubic("clean.npz", cube.astype(np.uint16))
    assert d["preprocess"]["hi"] < 1300
    assert abs(psnr - want) < 2  # 35 dB too high before
    assert len(d["Xte"]) == len(clean["Xte"]) - 1  # the tile with the wrapped number is not scored
    assert any("65534 and more" in w and "int16" in w for w in d["warnings"])


@pytest.mark.parametrize("seed", range(3))
def test_bug_331_the_default_hsi_split_judges_every_class(tmp_path, seed):
    """Was: the default block split left 2 to 5 of the 14 classes of Botswana without a training pixel."""
    from scipy.io import loadmat

    found = loadmat(_A6_ROOT / "examples" / "hsi" / "botswana" / "input" / "Botswana_gt.mat")
    gt = next(v for k, v in found.items() if k[0] != "_").astype(np.int64)
    cube = np.random.default_rng(0).normal(size=(*gt.shape, 3)).astype(np.float32)
    np.savez(tmp_path / "scene.npz", cube=cube, gt=gt)
    d = plugins.get_plugin("hsi").prepare(
        _hsi_args(tmp_path / "scene.npz", "--patch", "9", "--pca", "0", "--seed", str(seed))
    )
    for part in ("tr", "va", "te"):
        assert set(d["y_raw"][part]) == set(range(14)), part
    assert d["info"]["n_dropped_by_margin"] < 0.3 * (gt > 0).sum()  # was 46 to 70 %


def test_bug_335_the_extra_splits_of_hsi_share_the_test_pixels(tmp_path):
    """Was: every extra split drew new test pixels, so the test scores of a default design were always
    marked optimistic and no win could be declared."""
    from dlnet import design_run

    args = _hsi_args(_hsi_scene(tmp_path), "--patch", "5", "--pca", "6")
    plugin = plugins.get_plugin("hsi")
    folds, optimistic = design_run._build_folds(
        plugin, args, plugin.prepare(args), plugin.default_cv_splits(args)
    )
    assert optimistic is False and len(folds) == 3
    tests = [set(f["split"]["test"].tolist()) for f in folds]
    assert tests[0] == tests[1] == tests[2]
    for f in folds:
        assert not tests[0] & {*f["split"]["train"].tolist(), *f["split"]["val"].tolist()}
    assert len({tuple(f["split"]["val"].tolist()) for f in folds}) > 1


def test_bug_332_csv_with_text_or_forecasting_plugin_never_suggests_pickle(tmp_path, capsys):
    """Was: passing a CSV with `--plugin text` or `--plugin forecasting` ran `np.load` on the CSV
    and failed with numpy's 'This file contains pickled (object) data. If you trust the file you
    can load it unsafely ...', which is wrong and dangerous advice for a CSV."""
    from dlnet import array_data, cli, plugins

    text_csv = tmp_path / "reviews.csv"
    rows = ["text,label"] + [
        f'"{"great excellent wonderful " if i % 2 == 0 else "terrible awful broken "}item {i}",'
        f"{'pos' if i % 2 == 0 else 'neg'}"
        for i in range(40)
    ]
    text_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Direct array_data / plugin calls on a CSV must never emit numpy's pickle advice
    with pytest.raises(SystemExit) as e1:
        array_data.load(str(text_csv))
    assert "pickle" not in str(e1.value).lower() and "unsafely" not in str(e1.value).lower()
    with pytest.raises(SystemExit) as e2:
        array_data.load_x(str(text_csv))
    assert "pickle" not in str(e2.value).lower() and "unsafely" not in str(e2.value).lower()

    # `dlnet design --data reviews.csv --plugin text` auto-imports and succeeds cleanly
    out_t = tmp_path / "out_text"
    rc = cli.main([
        "design", "--data", str(text_csv), "--plugin", "text",
        "--budget", "20ep", "--per-family", "1", "--zoo", "1", "--evolve", "0",
        "--out", str(out_t),
    ])  # fmt: skip
    err_t = capsys.readouterr().err
    assert rc == 0 and "pickle" not in err_t.lower() and (out_t / "leaderboard.json").exists()

    # Same for forecasting CSV with `--plugin forecasting`
    fc_csv = tmp_path / "sales.csv"
    fc_rows = ["date,sales"] + [
        f"2025-{(i // 28) % 12 + 1:02d}-{i % 28 + 1:02d},{10.0 + (i % 7) * 0.5:.2f}"
        for i in range(200)
    ]
    fc_csv.write_text("\n".join(fc_rows) + "\n", encoding="utf-8")
    out_f = tmp_path / "out_fc"
    rc_f = cli.main([
        "design", "--data", str(fc_csv), "--plugin", "forecasting",
        "--lookback", "8", "--horizon", "2",
        "--budget", "20ep", "--per-family", "1", "--zoo", "1", "--evolve", "0",
        "--out", str(out_f),
    ])  # fmt: skip
    err_f = capsys.readouterr().err
    assert rc_f == 0 and "pickle" not in err_f.lower() and (out_f / "leaderboard.json").exists()
    assert plugins.get_plugin("text").detect(str(text_csv)) == 0.0


def test_bug_334_csv_with_date_column_warns_and_supports_time_split(tmp_path):
    """Was: a CSV with `date, store, sales` and `--target sales` ran as a tabular dataset with a
    silent random split of rows in time order, leaking future rows into training."""
    from dlnet import cli, plugins

    csv = tmp_path / "sales.csv"
    lines = ["date,store,sales"]
    for i in range(100):
        # Strictly increasing sales with time and daily dates
        month = (i // 28) + 1
        day = (i % 28) + 1
        lines.append(f"2025-{month:02d}-{day:02d},S{i % 3},{100.0 + i * 2.0:.1f}")
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. Without --time: never splits silently; warns about date column, forecasting, and --time
    args_rand = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "sales", "--plugin", "tabular"]
    )
    d_rand = plugins.get_plugin("tabular").prepare(args_rand)
    joined = "\n".join(d_rand.get("warnings") or [])
    assert "date" in joined and "forecasting" in joined and "--time date" in joined

    # 2. With --time date: splits strictly in time order (oldest train, middle val, newest test)
    args_time = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "sales", "--plugin", "tabular", "--time", "date"]
    )
    d_time = plugins.get_plugin("tabular").prepare(args_time)
    assert float(d_time["y_raw"]["tr"].max()) < float(d_time["y_raw"]["va"].min())
    assert float(d_time["y_raw"]["va"].max()) < float(d_time["y_raw"]["te"].min())
    assert d_time["preprocess"]["time_column"] == "date"
    assert any("time order" in w for w in d_time.get("warnings") or [])


def _pv_result(seeds, hit):
    """Scores and per-sample record of a network that is right where `hit[seed]` is 1."""
    did = [
        {"kind": "accuracy", "class": np.arange(len(hit[s])) % 2, "hit": hit[s], "truth": "t",
         "unit": "sample"} for s in seeds]  # fmt: skip
    return [float(np.mean(hit[s])) for s in seeds], did


def test_bug_329_a_gain_on_every_tile_is_a_win_although_one_psnr_is_uncertain():
    """Was: "No significant win" for a network that beat bicubic interpolation on 38 of 38 tiles by
    0.46 dB: the margin was compared with the error of ONE PSNR (1.0 dB), which the tiles share."""
    rng = np.random.default_rng(0)
    level = np.exp(rng.normal(size=(38, 1)))  # tiles differ by far more than the two models do

    def did(factor):
        se = level * factor * np.exp(rng.normal(0, 0.03, (38, 4))) * 1e-3
        return {"kind": "psnr", "se": se, "truth": "t", "units": None, "unit": "tile"}

    def score(st):
        return float(np.mean(-10 * np.log10(st["se"].mean(0))))

    net = [{"va": did(0.9), "te": did(0.9)} for _ in range(3)]
    vals, tests = ([score(s[sp]) for s in net] for sp in ("va", "te"))
    bic = {"va": did(1.0), "te": did(1.0)}
    top = {"val_mean": float(np.mean(vals)), "val_std": float(np.std(vals)), "epochs": 4, "n_seeds": 3,
           "test": {"score": float(np.mean(tests))}, "samples": net,
           "runs": {"run": [0, 1, 2], "split": [0, 0, 0]}}  # fmt: skip
    ref = {"name": "bicubic", "samples": bic, **{sp: {"score": score(bic[sp])} for sp in bic}}
    v = export.verdict(top, [ref], 38, "super_resolution", "psnr", 38, seed_counts=[3])
    assert v["val_margin"] < 0.7 < search.sampling_noise(30.0, "psnr", 38)
    assert v["beats_reference"] is True
    # the same flaw put a network that is clearly behind into the group of the first one
    second = {**top, "samples": [bic] * 3, "val_mean": ref["va"]["score"], "val_std": 0.0}
    rows = [{**r, "val_noise": 1.0} for r in (top, second)]
    assert [r["group"] for r in search.assign_groups(rows, ordered=True)] == [0, 1]


def test_bug_330_a_benchmark_does_not_call_a_handful_of_samples_better(tmp_path):
    """Was: "better" for 3 more right answers out of 200, because every seed repeats the same few
    samples: the spread over the seeds says nothing about another validation set."""
    from types import SimpleNamespace

    from dlnet import benchmark

    base = np.ones(200, dtype=np.int8)
    base[:13] = 0
    mine = np.ones(200, dtype=np.int8)
    mine[13:23] = 0
    seeds = range(5)
    hits = {"original": {}, "b1": {}}
    for s in seeds:  # the seeds change a sample or two
        hits["original"][s], hits["b1"][s] = mine.copy(), base.copy()
        hits["original"][s][30 : 30 + s % 2] = 0
        hits["b1"][s][40 : 40 + s % 3] = 0
    items, views = [], {}
    for net, hit in hits.items():
        vals, did = _pv_result(seeds, hit)
        for s in seeds:
            tid = f"tr-{net}-{s}"
            (tmp_path / "trials" / tid).mkdir(parents=True)
            np.savez(tmp_path / "trials" / tid / "samples.npz",
                     **{f"{sp}.{k}": v for sp in ("va", "te") for k, v in did[s].items()})  # fmt: skip
            score = {"score": vals[s]}
            views[tid] = {"status": "succeeded", "error": None, "best_val": vals[s], "seconds": 1.0,
                          "epochs_done": 1, "final": {"val": score, "test": score}}  # fmt: skip
            items.append({"variant": net, "seed": s, "phase": "eval", "trial": tid, "error": None})
    nets = [{"id": "original", "kind": "yours", "name": "mine"}, {"id": "b1", "kind": "baseline", "name": "base"}]  # fmt: skip
    folder = tmp_path / "benchmarks" / "b"
    folder.mkdir(parents=True)
    state = {"id": "b", "status": "done", "seeds": list(seeds), "epochs": 1, "nets": nets, "items": items}  # fmt: skip
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    ws = SimpleNamespace(root=tmp_path, rel=str)
    got = benchmark.Benchmarks(SimpleNamespace(ws=ws, get=lambda t: dict(views[t]))).get("b")
    row = got["analysis"]["rows"][0]
    assert row["delta"] > row["noise"] and row["p_adj"] < 0.05  # the seeds agree
    assert row["verdict"] == "not distinguishable"
    assert "validation samples do not confirm" in row["words"]


@pytest.mark.regression
def test_bug_336_a_classification_scene_of_wrapped_numbers_is_named(tmp_path, capsys):
    """Was: `--plugin hsi` read small negative reflectances stored as 65535, 65534... (KSC) as the
    largest values of the scene and said nothing; the PCA then follows those pixels. Super-resolution
    of the same file named them (BUG-333)."""
    from dlnet import cli
    from dlnet.plugins import get_plugin

    rng = np.random.default_rng(0)
    cube = rng.integers(20, 400, (32, 32, 6)).astype(np.int16)
    cube[rng.random(cube.shape) < 0.01] = -3
    gt = np.repeat(np.repeat(np.arange(64).reshape(8, 8) % 2 + 1, 4, 0), 4, 1)

    def warnings(stored):
        np.savez(tmp_path / "s.npz", cube=stored, gt=gt)
        args = cli.build_parser().parse_args(
            ["design", "--data", str(tmp_path / "s.npz"), "--plugin", "hsi", "--split", "pixel",
             "--patch", "1", "--pca", "3", "--cube-key", "cube", "--gt-key", "gt"])  # fmt: skip
        return " ".join(get_plugin("hsi").prepare(args)["warnings"])

    said = warnings(cube.astype(np.uint16))
    assert "65533 and more, far from all other values" in said
    assert "save the cube with cube.astype('int16')" in said
    assert "save the cube with" in capsys.readouterr().out
    assert "int16" not in warnings(cube)
    full = rng.integers(0, 65536, cube.shape).astype(np.uint16)  # a scene that uses all 16 bits
    assert "int16" not in warnings(full)


@pytest.mark.regression
def test_bug_337_the_probe_of_a_long_recording_takes_a_bounded_number_of_steps():
    """Was: checking and costing a network ran every step of its recurrences on the meta device,
    several Python calls each, so a design on 2000-value recordings spent minutes before the first
    training. The operations are counted, not timed."""
    pytest.importorskip("torch")
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from dlnet.plugins import get_plugin
    from dlnet.plugins.arrays import SPACE
    from dlnet.zoo import core, cost, families

    class Calls(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))

    def calls(name, length):
        cfg = {"family": name, **{k: v[0] for k, v in SPACE[name].items()}}
        try:
            families.complete(cfg, "timeseries", (1, length), 2)
            with Calls() as c, torch.device("meta"):
                cost.model_cost(core.build_model(cfg), (1, length), 32, "ser")
        except ValueError:  # this family does not take the length
            return None
        return c.n

    for name in get_plugin("audio").families:
        long = calls(name, 2000)
        assert long == calls(name, 200), name
        assert long is None or long < 5000, name


@pytest.mark.regression
def test_bug_347_the_svm_references_of_a_scene_run_side_by_side(tmp_path, monkeypatch):
    """Was: the six SVM fits of the hsi references ran one after the other on one thread, each with a
    prediction of the whole test split: 100 of the 60 seconds of a one-minute design on PaviaU, and
    one network got trained. Now they run together, and only the chosen C predicts the test."""
    import threading

    import sklearn.svm

    from dlnet import cli, threads
    from dlnet.plugins import get_plugin

    rng = np.random.default_rng(0)
    gt = np.repeat(np.repeat(np.arange(64).reshape(8, 8) % 2 + 1, 4, 0), 4, 1)
    cube = gt[..., None] * 0.4 + rng.normal(size=(32, 32, 6))
    np.savez(tmp_path / "s.npz", cube=cube, gt=gt)
    args = cli.build_parser().parse_args(
        ["design", "--data", str(tmp_path / "s.npz"), "--plugin", "hsi", "--split", "pixel",
         "--patch", "1", "--pca", "0", "--cube-key", "cube", "--gt-key", "gt"])  # fmt: skip
    data = get_plugin("hsi").prepare(args)
    n_test = len(data["y_raw"]["te"])

    # what the sequential code gave: the best C on validation, its first one on a tie
    plain = {}
    for fname, extra in (
        ("spectral", 1),
        ("spectral_spatial", 2),
    ):  # --patch 1: the mean is the pixel
        F = {s: np.hstack([data["Xnp"][s]] * extra) for s in ("tr", "va", "te")}
        fits = [sklearn.svm.SVC(C=c, gamma="scale").fit(F["tr"], data["y_raw"]["tr"])
                for c in (1, 10, 100)]  # fmt: skip
        val = [float((m.predict(F["va"]) == data["y_raw"]["va"]).mean()) for m in fits]
        best = fits[int(np.argmax(val))]
        plain[f"svm_rbf_{fname}"] = (max(val), float((best.predict(F["te"]) == data["y_raw"]["te"]).mean()))  # fmt: skip

    together, tested = threading.Barrier(2), []

    class Watched(sklearn.svm.SVC):
        def fit(self, X, y):
            together.wait(timeout=60)  # one fit after the other never passes
            return super().fit(X, y)

        def predict(self, X):
            tested.extend([self.C] if len(X) == n_test else [])
            return super().predict(X)

    monkeypatch.setattr(sklearn.svm, "SVC", Watched)
    with threads.limit(2):
        got = {r["name"]: (r["va"]["accuracy"], r["te"]["accuracy"])
               for r in get_plugin("hsi").reference(data)}  # fmt: skip
    for name, scores in plain.items():
        assert got[name] == pytest.approx(scores), name
    assert len(tested) == 2  # one per feature set


@pytest.mark.regression
def test_bug_348_a_date_pattern_pandas_cannot_read_names_the_option(tmp_path):
    """Was: `--date-format %Q` answered "'Q' is a bad directive in format '%Q'" as if the data were
    unusable, without the option to correct."""
    from dlnet import importers
    from dlnet.cli_util import CliError

    csv = tmp_path / "s.csv"
    csv.write_text("d,y\n" + "".join(f"2024-01-{i:02d},{i}\n" for i in range(1, 29)))
    with pytest.raises(CliError, match=r"--date-format '%Q' is not a date pattern.*pass dmy") as e:
        importers.import_data(
            csv,
            as_kind="forecasting",
            options={"time": "d", "target": "y", "date_format": "%Q"},
            out=tmp_path / "o.npz",
        )
    assert e.value.error_id == "E-OPTION-VALUE"


# ------------------------------- BUG-338 to BUG-346: the dashboard, used on real hyperspectral scenes


def _en():
    return json.loads((_test_ui.UI / "i18n" / "en.json").read_text(encoding="utf-8"))


def _ui_get(srv, port, path):
    return _test_ui._req(port, "GET", path, None, {"X-DLNet-Token": srv.app.token})


def _guess_gt(data, paths):
    """`guessGt` of forms.js with the words and the file kinds the page has (no JS runtime in the
    test image: the rule is repeated here, its constants are read from the page)."""
    src = _js("forms.js")
    marks = set(re.findall(r'"(\w+)"', re.search(r"const GT_WORDS = \[([^\]]+)\]", src)[1]))
    noise = set(re.findall(r'"(\w+)"', re.search(r"const SCENE_WORDS = \[([^\]]+)\]", src)[1]))
    kinds = tuple(re.findall(r'"(\.\w+)"', re.search(r"const ARRAY_EXT = \[([^\]]+)\]", src)[1]))

    def words(p):
        return re.split(r"[ _.-]+", p.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower())

    def stem(p):
        return "_".join(w for w in words(p) if w not in marks | noise)

    folder = data.rpartition("/")[0]
    near = [p for p in paths if p.rpartition("/")[0] == folder and p.endswith(kinds)]
    labels = [p for p in near if marks & set(words(p)) and p != data]
    if not data.endswith(kinds) or marks & set(words(data)):
        return ""
    same = [p for p in labels if stem(p) == stem(data)]
    cubes = [p for p in near if not marks & set(words(p))]
    return same[0] if same else labels[0] if len(labels) == len(cubes) == 1 else ""


def test_bug_338_the_ground_truth_guess_belongs_to_the_scene():
    """Was: the first file with "gt" in its name, so PaviaU.mat got Indian_pines_gt.mat."""
    names = ["Indian_pines_corrected", "Indian_pines_gt", "KSC", "PaviaU_gt", "PaviaU"]
    files = [f"data/{n}.mat" for n in names]
    assert _guess_gt("data/PaviaU.mat", files) == "data/PaviaU_gt.mat"
    assert _guess_gt("data/Indian_pines_corrected.mat", files) == "data/Indian_pines_gt.mat"
    assert _guess_gt("data/KSC.mat", files) == ""  # its labels are not here: no guess
    assert _guess_gt("data/PaviaU_gt.mat", files) == ""
    assert _guess_gt("data/paviau.mat", ["data/gt_PaviaU.mat", "data/x_gt.mat"]) == (
        "data/gt_PaviaU.mat"
    )
    assert _guess_gt("a/PaviaU.mat", ["a/PaviaU.mat", "b/PaviaU_gt.mat"]) == ""
    # one cube and one label file: they belong together whatever their names are
    assert _guess_gt("a/scene.mat", ["a/scene.mat", "a/groundtruth.mat"]) == "a/groundtruth.mat"
    rule = _js("forms.js", "export function guessGt", "\n}")
    assert "folderOf(p) === folderOf(data)" in rule and "sceneStem(p) === sceneStem(data)" in rule
    assert "labels.length === 1 && cubes.length === 1" in rule


def test_bug_338_a_chosen_ground_truth_is_tried():
    """Was: a cube without its labels failed the detection, and choosing the ground truth never ran it
    again: Run and Estimate stayed disabled for ever."""
    page = _js("pages/new.js")
    draw = _js("pages/new.js", "function drawGt()", "function toolArgs()")
    assert re.search(r"onchange: \(e\) => \{ st\.gt = e\.target\.value; .*detect\(true\); \}", draw)
    failed = page[page.index("} catch (e) {\n      if (mine !== seq) return;") :]
    failed = failed[: failed.index("ui.detecting = false;")]
    # the guess is tried once: it is made only when nothing was guessed or chosen before
    assert "!st.gt && !st.gtTouched" in failed and "st.gtTouched = true" in failed
    assert failed.index("st.gtTouched = true") < failed.index("return detect(true)")
    assert failed.index("return detect(true)") < failed.index("ui.detectFailed = true")
    assert page.count("guessGt(") == 1  # not on a scene that was read: its labels may be inside
    assert "st.gtTouched = false" in page  # another scene is guessed again


def test_bug_338_a_plugin_that_was_chosen_is_not_blocked():
    """Was: the detection ran without the options of the form, so a super-resolution design, which
    needs no ground truth, could not start either."""
    from dlnet import mcp_schema

    page = _js("pages/new.js")
    names = re.search(r"export const DATA_OPTIONS = \[([^\]]+)\]", page)[1]
    # every option about the data that the server's check takes, and none it would refuse
    assert set(re.findall(r'"(\w+)"', names)) == set(mcp_schema.DATA_ARGS) - {
        "data",
        "gt",
        "target",
    }
    assert "ui.detectFailed && !extra().plugin" in page
    assert 'tool("dlnet_profile", detectArgs())' in page
    # a change of any option asks the server again, under the advanced ones and on the card alike
    assert "optionForm(advanced(), st.extra, onOption)" in page
    assert "settingsForm(design.options, card(), st.extra, onOption)" in page
    d = _en()
    assert "hsi_sr" in d["new.gt_need"] and "pass --gt" not in d["new.gt_need"]


def test_bug_339_the_run_page_shows_the_warnings_of_the_run():
    """Was: "4 epochs only, 75 candidates did not fit" stood in leaderboard.json and in the terminal,
    and the page did not say it."""
    page = _js("pages/run.js")
    assert "b.warnings" in page
    render = page[page.index("if (b) {") :]
    assert render.index("warningList(b.warnings)") < render.index("boardTable(b, name, run)")
    box = _js("pages/run.js", "function warningList", "\n}")
    assert ".map(" in box and ".slice(" not in box and '"details"' not in box


def test_bug_339_a_network_that_lost_is_called_worse():
    """Was: "does not clearly beat" for a network below the reference with its whole interval."""
    rule = _js("scores.js", "export function verdictKey", "\n}")
    said = re.sub(r'"\s+f?"', "", Path(export.__file__).read_text(encoding="utf-8"))
    assert 'not v["few_units"] and v["val_margin"] < -v["val_noise"]' in said
    assert "!v.few_units && v.val_margin < -v.val_noise" in rule  # the same rule
    page = _js("pages/run.js")
    assert page.count("verdictLine(v)") == 2
    assert '"run.not_beats"' not in page  # every place asks the one rule
    words = _en()["run.worse"]
    for part in ("worse than the best reference ({ref})", "not just inconclusive", "beyond the noise"):  # fmt: skip
        assert part in words and part.split(" (")[0] in said


def test_bug_340_the_difference_to_the_first_model_is_filled_in():
    """Was: an empty cell for every design and for the reference."""
    table = _js("pages/run.js", "function boardTable", "/** The map")
    assert "vsCell(r.vs_top1)" in table and "vsCell(vsReference(b.verdict, ref.name))" in table
    flip = _js("scores.js", "export function vsReference", "\n}")
    # the verdict holds #1 minus reference, the column this row minus #1
    assert "diff: -p.diff, low: -p.high, high: -p.low" in flip
    assert "p.reference !== name" in flip
    tip = _en()["term.vs"]
    assert "this row minus #1" in tip.lower() and "95 %" in tip


def test_bug_341_one_noise_on_every_page(ui):
    """Was: 29.422 ± 0.971 on the run page and 29.4221 ± 0.0297 on the Models page for one score."""
    srv, _ = ui
    run = srv.app.ws.root / "runs" / "r"
    run.mkdir(parents=True)
    row = {"name": "top1_a", "rank": 1, "val_mean": 29.42208, "val_std": 0.02967, "val_noise": 0.97111,
           "noise_source": "validation sampling", "n_runs": 3, "test": {"score": 29.7}}  # fmt: skip
    (run / "leaderboard.json").write_text(json.dumps({"top_k": [row], "metric": "psnr"}))
    for got in (srv.app.runs()[0], srv.app.models()[0]):
        assert got["val_noise"] == 0.97111 and got["noise_source"] == "validation sampling"
    for page in ("compare.js", "pages/run.js", "pages/runs.js", "pages/models.js", "pages/model.js"):  # fmt: skip
        src = _js(page)
        assert "score(" in src, page  # the helper writes the value, its noise and the digits
        assert "±" not in src and "val_std" not in src, page
    helper = _js("scores.js")
    assert "r.val_noise ??" in helper and "noise_source" in helper
    d = _en()
    assert "sampling error" in d["noise.sampling"] and "runs" in d["noise.runs"]
    assert "noise across" not in d["run.legend"] + d["term.val"]


def test_bug_342_same_splits_are_not_called_different():
    """Was: the sentence appeared whenever `val_adjusted` was stored, also when it changed nothing."""
    rule = _js("scores.js", "export const uneven", ";")
    assert "(r.val_adjusted ?? r.val_mean) !== r.val_mean" in rule
    page = _js("pages/run.js")
    assert "uneven(b.top_k)" in page and "val_adjusted !== undefined" not in page


def test_bug_343_a_change_of_page_closes_the_dialogs():
    """Was: the comparison stayed over the next page after Back or Alt+2."""
    close = _js("components.js", "export function closeDialogs", "\n}")
    assert "[...OPEN].reverse()" in close and ".close()" in close
    route = _js("router.js", "export async function route()")
    assert "if (changed) closeDialogs();" in route
    assert route.index("closeDialogs()") < route.index("def.view(")
    # an answer that comes after the page was left opens nothing
    compare = _js("compare.js", "export async function openCompare")
    assert compare.index("location.hash") < compare.index("await tool(")
    assert "if (location.hash !== at) return;" in compare


def test_bug_344_a_folder_without_git_is_a_normal_state(ui, tmp_path, monkeypatch):
    """Was: a red "Something went wrong" on Git & Sync, Experiments and Worktrees."""
    from dlnet import projects_service

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    folder = tmp_path / "plain"
    folder.mkdir()
    projects_service.open_project({"path": str(folder)})
    assert projects_service.list_projects()["projects"][0]["state"] == "no_git"  # the page reads it
    for page, ask in (("pages/project_git.js", '"/api/projects/git"'),
                      ("pages/project_exp.js", '"/api/projects/exp"'),
                      ("pages/project_more.js", '"/api/projects/worktrees"')):  # fmt: skip
        src = _js(page)
        assert src.index('cur.state === "no_git"') < src.index(ask), page
        assert "noGit(cur" in src, page
    # every page of the repository: GitHub and Health failed the same way
    more = _js("pages/project_more.js")
    assert (
        more.count("withProject(main, params, async")
        == more.count('() => t("projects.no_git_')
        == 3
    )
    box = _js("pages/project_common.js", "export function noGit", "\n}")
    assert "git init -b main" in box and "commandBox(" in box
    d = _en()
    assert all(
        d[k]
        for k in (
            "projects.no_git",
            "projects.no_git_git",
            "projects.no_git_exp",
            "projects.no_git_health",
        )
    )


def test_bug_344_a_run_without_a_folder_is_explained(ui):
    """Was: "no run 'x' List what exists first (`dlnet_jobs`, `dlnet_files runs`, ...)"."""
    srv, port = ui
    st, body = _ui_get(srv, port, "/api/run/gone")
    assert st == 400 and body["error_id"] == "E-NOT-FOUND"
    page = _js("pages/run.js")
    assert 'e.code !== "E-NOT-FOUND"' in page and "missingRun(" in page
    assert "this.code = code" in _js("api.js")
    assert not [k for k, v in _en().items() if k.startswith("run.none") and "dlnet_" in v]


def test_bug_344_a_message_for_a_person_names_no_mcp_tool():
    from dlnet import errors

    src = _js("api.js", "export function sentence", "\n}")
    tool = re.search(r"/(\S*dlnet_\S*)/\.test\(next\)", src)[1].replace("\\w", r"\w")
    lead = re.search(r"next\.replace\(/(.+?)/i?,", src)[1]
    hidden = {k for k, e in errors.CATALOG.items() if re.search(tool, e.next)}
    assert {"E-NOT-FOUND", "E-JOB-BUSY"} <= hidden and "E-GITOPS" not in hidden
    assert re.match(lead, errors.CATALOG["E-GITOPS"].next)
    assert "/[.!?:]$/" in src  # the two sentences do not run together


def test_bug_345_the_chat_dock_says_what_exists():
    """Was: "The chat arrives in an upcoming release", while `dlnet chat` was there since 2.7."""
    d, dock = _en(), _js("chat_dock.js")
    assert "upcoming" not in d["chat.empty"] and "terminal" in d["chat.empty"]
    assert '"dlnet", "chat", ' in dock and '["--workspace", S.state.workspace]' in dock
    assert "commandBox(" in dock and "copy(" in _js("components.js", "export const commandBox", ";")
    assert "#/settings/ai" in dock
    assert cli.build_parser().parse_args(["chat", "--workspace", "x"]).workspace == "x"


def test_bug_346_small_texts_of_the_dashboard():
    """Was: an empty Confusion tab for super-resolution, red warnings for optional tools, "353,815 MB"
    and "1 runs"."""
    tabs = _js("pages/run.js", "function topTabs", "const bar = ")
    assert re.search(r'task === "classification" \? \["confusion"', tabs)
    # an optional program is recognised by the id of its check, the ids of dlnet/doctor.py
    from dlnet import doctor

    src = _js("components.js", "const OPTIONAL = ", ";")
    optional = re.compile(re.search(r"/(.+)/", src)[1])
    checks = [*doctor.check_colab(), *doctor.check_agents()]
    assert {c["status"] for c in checks} == {"warn"}  # none is installed here
    assert all(optional.search(c["id"]) for c in checks)
    assert not any(optional.search(c["id"]) for c in [*doctor.check_disk(), *doctor.check_python()])
    size = re.compile(re.search(r"\.replace\(/(.+?)/,", _js("components.js", "const OPTIONAL"))[1])
    assert size.search(doctor.check_disk()[0]["detail"])
    for page in ("pages/system.js", "pages/first_run.js"):
        assert "checkView(" in _js(page), page
    form = re.compile(re.search(r"replace\(/(.+?)/g", _js("core.js", "export function t("))[1])
    lead = _en()["models.lead"]
    one = form.sub(lambda m: m[2], lead)
    assert "network designed in {r} run:" in one
    assert "networks designed in {r} runs:" in form.sub(lambda m: m[3], lead)


# ------------------------------- BUG-350: the estimate on the page was for another run


def _page_words(name):
    return set(re.findall(r'"(\w+)"', re.search(rf"const {name} = \[([^\]]+)\]", _js("pages/new.js"))[1]))  # fmt: skip


def test_bug_350_the_estimate_plans_the_command_that_run_starts(ui):
    """Was: Estimate called the tool `dlnet_plan` with the options about the data only, so `--zoo 2`
    or `--device cpu` changed the run and not its estimate; a plan started as a command had no
    result to show."""
    srv, port = ui
    ws = srv.app.ws.root
    rows = "".join(f"{i},{i % 7},{i % 2}\n" for i in range(60))
    (ws / "data" / "t.csv").write_text("a,b,y\n" + rows)
    values = {"data": "data/t.csv", "target": "y", "budget": "5ep", "zoo": 2, "per_family": 1}
    st, b = _ui_post(srv, port, "/api/command", {"command": "plan", "values": values})
    assert st == 200 and "--zoo=2" in b["argv"], b
    job = srv.app.svc.call("dlnet_job", {"job_id": b["job_id"], "wait": 120})
    assert job["ok"] is True, job
    assert job["plan"]["data"].endswith("t.csv") and job["plan"]["seconds_total"] >= 0
    # a file the person asked for is used (the form of the Commands page)
    st, b = _ui_post(srv, port, "/api/command",
                     {"command": "plan", "values": {**values, "save": "data/p.json"}})  # fmt: skip
    job = srv.app.svc.call("dlnet_job", {"job_id": b["job_id"], "wait": 120})
    assert job["ok"] is True and (ws / "data" / "p.json").exists(), job
    page = _js("pages/new.js")
    ask = _js("pages/new.js", "async function estimate()", "async function start()")
    assert '{ command: "plan", values: planValues(planned) }' in ask
    assert "dlnet_plan" not in page
    assert ".grid3 > .alert { grid-column: 1 / -1; }" in (_test_ui.UI / "app.css").read_text()
    # what only writes files is not part of an estimate
    assert _page_words("OUTPUT_OPTIONS") == {"out", "save_split", "json", "view_mb"}


def test_bug_350_options_the_estimate_cannot_use_are_named(tmp_path, monkeypatch, capsys):
    """The page lists them; the list is every option of `design`, except those of one kind of data,
    that `dlnet plan` does not read."""
    csv = tmp_path / "t.csv"
    csv.write_text("a,b,y\n" + "".join(f"{i},{i % 7},{i % 2}\n" for i in range(60)))
    read = set()

    class Args(argparse.Namespace):
        def __getattribute__(self, name):
            if not name.startswith("_"):
                read.add(name)
            return super().__getattribute__(name)

    from dlnet import plan

    line = ["plan", "--data", str(csv), "--target", "y", "--budget", "5ep", "--zoo", "2",
            "--per-family", "1", "--papers", str(tmp_path)]  # fmt: skip
    args = Args(**vars(cli.build_parser().parse_args(line)))
    read.clear()
    assert plan.run(args) == 0
    capsys.readouterr()
    design = next(c for c in _schema.commands() if c["name"] == "design")
    shared = {o["dest"] for o in design["options"] if not o["group"].startswith("Plugin options")}
    named = _page_words("NOT_PLANNED")
    # the cache and the places of the output change no estimate
    assert named == shared - read - _page_words("OUTPUT_OPTIONS") - {"no_cache"}
    assert "--evolve" in {o["flag"] for o in design["options"] if o["dest"] in named}
    ask = _js("pages/new.js", "async function estimate()", "async function start()")
    assert "notPlanned(design.options, planned)" in ask
    assert "{list}" in _en()["plan.not_planned"]


@pytest.mark.regression
def test_bug_353_the_first_step_on_a_cold_device_does_not_set_the_time_of_an_epoch(monkeypatch):
    """Was: an epoch was predicted from the very first training step. On a GPU that step also loads
    and tunes the kernels: ConvNeXt on PaviaU was predicted at 278 s per epoch and took 0.33 s, so a
    design with a time budget refused networks that fit. A diffusion trainer also drew other noise
    after the prediction than without it."""
    torch = pytest.importorskip("torch")
    import time

    from dlnet import core

    clock = {"now": 0.0}

    class Net(torch.nn.Module):
        real = False

        def __init__(self, times):
            super().__init__()
            self.f, self.times, self.passes = torch.nn.Linear(4, 2), times, 0

        def forward(self, x):
            took = self.times[min(self.passes, len(self.times) - 1)]
            clock["now"] += took
            time.sleep(took if self.real else 0)
            self.passes += 1
            return self.f(x)

    X, y = torch.randn(100, 4), torch.arange(100) % 2
    data = {"task": "classification", "kind": "tabular", "shape": [4], "out_dim": 2, "in_dim": 4,
            "primary": "accuracy", "Xtr": X, "ytr": y, "Xva": X, "yva": y, "Xte": X, "yte": y,
            "y_raw": {}, "classes": [0, 1]}  # fmt: skip

    def probe(*times):
        net = Net(times)
        tr = core.Trainer(net, data, batch=10)  # 10 steps per epoch
        tr.gen.manual_seed(1)
        before = tr.gen.get_state(), torch.get_rng_state()
        sec = tr.probe_epoch_seconds()
        assert torch.equal(before[0], tr.gen.get_state())
        assert torch.equal(before[1], torch.get_rng_state())
        return pytest.approx(sec), net.passes

    monkeypatch.setattr(Net, "real", True)
    assert core.Trainer(Net((0.2, 0.0)), data, batch=10).probe_epoch_seconds() < 1  # was 2 and more
    monkeypatch.setattr(Net, "real", False)
    monkeypatch.setattr(core.Trainer, "_now", lambda self: clock["now"])
    assert probe(1.4, 0.002) == (0.02, 3)  # cold, warm, and one that shows it is settled
    assert probe(0.5, 0.5) == (5.0, 2)  # a processor: the second step says the same
    assert probe(9.0) == (90.0, 1)  # a slow network is not run again
    assert probe(0.64, 0.32, 0.16, 0.08, 0.04, 0.02) == (0.4, 5)  # and there is an end


def test_bug_351_a_blur_kernel_follows_the_image_to_its_device(monkeypatch):
    """Was: `hsi_sr_data.degrade` made the blur kernel on the CPU and never moved it, so an image on a GPU
    ended with "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same".
    Seen here without a GPU: the kernel is asked to go to the device of the image."""
    torch = pytest.importorskip("torch")
    from dlnet import hsi_sr_data

    moved = []
    real = hsi_sr_data.blur_kernel

    class Kernel(torch.Tensor):
        def to(self, *args, **kwargs):
            moved.append(args or kwargs)
            return super().to(*args, **kwargs).as_subclass(torch.Tensor)

    monkeypatch.setattr(
        hsi_sr_data, "blur_kernel", lambda *a, **kw: real(*a, **kw).as_subclass(Kernel)
    )
    out = hsi_sr_data.degrade(torch.rand(1, 3, 16, 16, device="meta"), 2, "gauss")
    assert out.shape == (1, 3, 8, 8) and out.device.type == "meta"
    assert any(torch.device("meta") in m for m in moved), moved


def test_bug_352_the_template_does_not_turn_tiles_of_a_motion_blur(tmp_path):
    """Was: the `hsi-sr` project template switched its flips off for `aniso-gauss` only. A motion blur has a
    direction too, so a flipped pair showed the network a blur that the scene does not have."""
    pytest.importorskip("torch")
    from pathlib import Path

    import dlnet

    text = (
        Path(dlnet.__file__).parent / "project" / "hsi_sr_files" / "src" / "training.py"
    ).read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("DIRECTED"))
    assert '"aniso-gauss"' in line and '"motion"' in line
    assert "scene.degradation not in DIRECTED" in text


def _bug_349_scene(h=320, w=96, bands=4):  # regions of 2 x 3 tiles
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:h, 0:w]
    waves = np.stack([np.sin(xx / a + yy / b) for a, b in ((3.1, 5.3), (4.7, 2.9), (7.3, 6.1))])
    cube = np.einsum("khw,kb->hwb", waves, rng.random((3, bands))) + 0.05 * rng.random(
        (h, w, bands)
    )
    return (cube - cube.min()).astype(np.float32)


def _bug_349_net(tile=None, scale=4):
    """Bicubic interpolation as a network without a choice; `tile`: it refuses every other input side."""
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.seen = set()

        def forward(self, x):
            if tile is not None and x.shape[-2:] != (tile, tile):
                raise RuntimeError("only the training tile")
            self.seen.add(tuple(x.shape[-2:]))
            up = torch.nn.functional.interpolate(
                x, scale_factor=scale, mode="bicubic", align_corners=False
            )
            return up + self.w

    return Net()


def _bug_349_truth_and_bicubic(cube, d, part, name):
    """Without DLNet's evaluation: the scene is made small, the region is cut out and enlarged in one piece."""
    import torch

    from dlnet import hsi_sr_data as D

    pre, (r, c, h, w) = d["preprocess"], d["info"]["regions"][name]
    full = torch.from_numpy((cube - pre["lo"]) / pre["hi"]).permute(2, 0, 1)[None].float()
    low = D.degrade(full, 4, pre["degradation"], pre["blur"])
    low = low[..., r // 4 : (r + h) // 4, c // 4 : (c + w) // 4]
    up = torch.nn.functional.interpolate(low, scale_factor=4, mode="bicubic", align_corners=False)
    return full[..., r : r + h, c : c + w].numpy(), up.numpy()


@pytest.mark.parametrize("part", ["va", "te"])
def test_bug_349_a_region_is_scored_in_one_piece(part):
    """Was: with fixed regions every 32 x 32 tile of the test region was restored alone, so every method had a
    wrong border around every tile: 0.2 to 0.3 dB, more than the difference between the networks."""
    pytest.importorskip("torch")
    from dlnet import core, plugins
    from dlnet import hsi_sr_data as D

    cube = _bug_349_scene()
    d = D.build(cube[None], scale=4, patch=32, degradation="gauss", split="region")
    truth, up = _bug_349_truth_and_bicubic(cube, d, part, {"va": "val", "te": "test"}[part])
    assert truth.shape == (1, 4, 64, 96) and len(d["y" + part]) == 6  # every tile has neighbours
    band = ((truth.astype(np.float64) - up) ** 2).mean((0, 2, 3))
    want = float(np.mean(-10 * np.log10(band)))
    rows = {r["name"]: r for r in plugins.get_plugin("hsi_sr").reference(d)}
    assert rows["bicubic_interpolation"][part]["psnr"] == pytest.approx(want, abs=1e-4)
    for tile in (None, 8):  # a network of any size, and one that only takes its training tile
        tr = core.Trainer(_bug_349_net(tile), d, device="cpu")
        assert tr.evaluate(part)["psnr"] == pytest.approx(want, abs=1e-4), tile
        st = core.samples_of(tr, part)  # the unit of the paired comparison stays the block
        assert len(st["se"]) == len(d["y" + part]) == len(st["units"])
        alone = rows["bicubic_interpolation"]["samples"][part]
        np.testing.assert_allclose(st["se"], alone["se"], rtol=1e-3)


def test_bug_349_the_seams_are_no_worse_than_the_inside():
    """Was: `predict.py` averaged overlapping tiles with their wrong borders, and the score saw every border."""
    torch = pytest.importorskip("torch")
    from dlnet import core
    from dlnet import hsi_sr_data as D

    cube = _bug_349_scene()

    class Border(torch.nn.Module):  # exact inside, wrong next to the border of what it is given
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            assert x.shape[-2:] == (8, 8)
            out = torch.ones(len(x), x.shape[1], 32, 32)
            out[..., 8:-8, 8:-8] = 0
            return out + self.w

    d = D.build(cube[None], scale=4, patch=32, degradation="gauss", split="region")
    tr = core.Trainer(Border(), d, device="cpu")
    tr.evaluate("te")
    _, _, h, w = d["info"]["regions"]["test"]
    whole = tr.last_pred.reshape(h // 32, w // 32, 4, 32, 32).transpose(2, 0, 3, 1, 4)
    whole = whole.reshape(4, h, w)
    assert not whole[:, 8:-8, 8:-8].any()  # the border of the region itself has no neighbours
    pre = d["preprocess"]
    t = D.Tiles(np.zeros((h // 4, w // 4, 4), np.float32), pre)
    again = (t.restore(tr.model) - pre["lo"]) / pre["hi"]
    np.testing.assert_allclose(again.transpose(2, 0, 1), whole, atol=1e-5)


def test_bug_349_restoration_regions_are_scored_in_one_piece():
    """Was: `image_restoration` with fewer than 5 images had the same fault: its tiles were restored alone."""
    torch = pytest.importorskip("torch")
    from dlnet import core, restoration_ref
    from dlnet import restoration_data as R

    cube = _bug_349_scene()
    d = R.build(cube[None], task="super_resolution", scale=4, patch=32, degradation="gauss", split="region")  # fmt: skip
    truth, up = _bug_349_truth_and_bicubic(cube, d, "te", "test")
    blocks = lambda a: a[0].reshape(4, a.shape[2] // 32, 32, -1, 32).transpose(1, 3, 0, 2, 4).reshape(-1, 4, 32, 32)  # fmt: skip
    want = R.metrics(blocks(truth), blocks(up), 4)["psnr"]
    rows = {r["name"]: r for r in restoration_ref.references(d)}
    assert rows["bicubic_interpolation"]["te"]["psnr"] == pytest.approx(want, abs=1e-4)
    for tile in (None, 8):
        tr = core.Trainer(_bug_349_net(tile), d, device="cpu")
        assert tr.evaluate("te")["psnr"] == pytest.approx(want, abs=1e-4)
    assert torch.equal(d["yte"], torch.from_numpy(d["y_raw"]["te"]))


# ------------------------------------------------------------------ BUG-354: figures that cut their text


def _bug_354_cut(svg):
    """The lines of text that leave the page to the left or right, measured with the widths of Helvetica."""
    import xml.etree.ElementTree as ET

    from dlnet.toolbox.plot.pdf import text_width

    root = ET.fromstring(svg)
    left, _, width, _ = map(float, root.get("viewBox").split())
    out = []
    for el in root.iter("{http://www.w3.org/2000/svg}text"):
        size = float(
            el.get("font-size") or {"title": 14, "axis-label": 11}.get(el.get("class"), 10)
        )
        wide = text_width(el.text, size, el.get("class") == "title")
        x = float(el.get("x"))
        if el.get("transform"):  # turned by 90 degrees
            ends = (x - size, x)
        else:
            x -= {"start": 0, "middle": wide / 2, "end": wide}[el.get("text-anchor")]
            ends = (x, x + wide)
        if ends[0] < left or ends[1] > left + width:
            out.append(el.text)
    return out


def test_bug_354_long_names_and_numbers_are_not_cut_at_the_edge_of_a_figure():
    """Was: `seed_variance` lost the end of "0.9100 +/- 0.0082" at the right edge even in its own example, and
    nine other figures cut long method, class or run names on the left or right."""
    from dlnet import ui_toolbox
    from dlnet.toolbox import plot

    a, b = "my_networks.py:SpectralAttentionNet", "iterative_back_projection_of_a_long_name"
    scores = {a: [-0.0123, -0.0168, -0.0078], b: [-0.0222, -0.0111, -0.0333], "mst": [-0.02, -0.03, -0.01]}  # fmt: skip
    rows = [{"name": k, "scores": v, "val_mean": v[0], "params": 10.0**6 * len(k), "score": v[0]} for k, v in scores.items()]  # fmt: skip
    points = {k: [(1, v[0]), (20000, v[1])] for k, v in scores.items()}
    true, pred, classes = [0, 1, 2] * 4, [0, 1, 1] * 4, {"labels": [a, b, "Buildings-Grass-Trees-Drives"]}  # fmt: skip
    soft = [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.5, 0.4]] * 4
    figures = {
        "ranking_bars": plot.ranking_bars(rows, metric="balanced_accuracy"),
        "paired_difference": plot.paired_difference({a: scores[a]}, scores[b], baseline_name=b, noise_threshold=0.0045),
        "cd_diagram": plot.cd_diagram(scores),
        "seed_variance": plot.seed_variance(scores),
        "pareto_front": plot.pareto_front(rows),
        "learning_curves": plot.learning_curves(points, same_epoch=20000),
        "budget_vs_score": plot.budget_vs_score(points),
        "confusion_matrix": plot.confusion_matrix(true, pred, **classes),
        "per_class_metrics": plot.per_class_metrics(true, pred, **classes),
        "oa_aa_kappa": plot.oa_aa_kappa(true, pred, **classes),
        "roc_curve": plot.roc_curve(true, soft, **classes),
        "pr_curve": plot.pr_curve(true, soft, **classes),
        "calibration_curve": plot.calibration_curve(true, soft),
        "verdict_strip": plot.verdict_strip({"best_reference": a + b, "beats_reference": True, "val_margin": -0.0123, "val_noise": 0.0045}),
    }  # fmt: skip
    assert set(figures) == set(plot.PLOTS)
    assert {k: cut for k, f in figures.items() if (cut := _bug_354_cut(f.svg))} == {}
    samples = {k: ui_toolbox.sample_figure(k).svg for k in plot.PLOTS}
    assert {k: cut for k, svg in samples.items() if (cut := _bug_354_cut(svg))} == {}
    # a figure whose text fits keeps its size, and the PDF page follows the wider picture
    assert 'viewBox="0 0 640 198"' in samples["ranking_bars"].replace(
        '"0 0 640 164"', '"0 0 640 198"'
    )
    assert figures["ranking_bars"].to_bytes("pdf").startswith(b"%PDF")


# ------------------------------------------------------------------ BUG-357: fusion of a cube with 200 bands


def _bug_357_profile(tmp_path, bands, *args):
    from dlnet import cli, design_run, plugins

    f = tmp_path / f"cube{bands}.npy"
    if not f.exists():
        np.save(f, np.random.default_rng(0).random((144, 144, bands), dtype=np.float32))
    a = cli.build_parser().parse_args(["design", "--data", str(f), "--plugin", "hsi_sr", *args, "--out", "x"])  # fmt: skip
    plugin = plugins.get_plugin("hsi_sr")
    return plugin, plugin.profile(design_run.prepare_data(plugin, a))


@pytest.mark.parametrize("bands", [103, 145, 200, 224])
def test_bug_357_every_fusion_family_has_several_sizes_that_fit(tmp_path, bands):
    """Was: the limit of parameters grew with the bands, a fusion network with their square: at 200 bands none fitted,
    at 145 bands one family of five."""
    from dlnet.zoo import families

    for scale, msi in (("2", "4"), ("4", "1"), ("8", "12")):
        plugin, prof = _bug_357_profile(tmp_path, bands, "--task", "fusion", "--scale", scale, "--msi-bands", msi)  # fmt: skip
        found = plugin.generate(prof, 8, 0)
        for family in families.HSI_FUSION:
            depths = {c["depth"] for c in found if c["family"] == family}
            assert len(depths) >= 2, (family, scale, msi, prof["max_params"])


def test_bug_357_the_limit_of_super_resolution_is_the_same_as_before(tmp_path):
    for scale, head in ((2, 460_800), (4, 1_843_200)):
        _, prof = _bug_357_profile(tmp_path, 200, "--scale", str(scale))
        assert prof["max_params"] == 200_000 + head


def test_bug_357_a_fusion_design_of_200_bands_ends_with_a_network(tmp_path):
    from dlnet import cli

    np.save(tmp_path / "c.npy", np.random.default_rng(0).random((96, 96, 200), dtype=np.float32))
    out = tmp_path / "run"
    args = ["design", "--data", str(tmp_path / "c.npy"), "--plugin", "hsi_sr", "--task", "fusion", "--budget", "2ep",
            "--per-family", "1", "--zoo", "0", "--evolve", "0", "--topk", "1", "--sr-patch", "16", "--out", str(out)]  # fmt: skip
    assert cli.main(args) == 0  # was exit code 4: no valid candidate, 0 were generated
    assert json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["top_k"]


def _bug_360_matlab(path, **arrays):
    """A file as MATLAB writes it with `save -v7.3`: 512 bytes of its own, then HDF5 with the axes reversed."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w", userblock_size=512) as f:
        for name, x in arrays.items():
            f[name] = x.T
    head = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Thu Dec 31 09:00:00 2026 HDF5 schema 1.00 ."
    with path.open("r+b") as f:
        f.write(head.ljust(124) + b"\x00\x02IM")
    return path


def test_bug_360_a_real_matlab_7_3_file_is_imported(tmp_path):
    """Was: the signature was looked for at byte 0 only, where no file of MATLAB has it: "unsupported file type"."""
    from dlnet import importers
    from dlnet.importers import hdf5

    cube = np.random.default_rng(0).random((12, 10, 6), dtype=np.float32)
    path = _bug_360_matlab(tmp_path / "scene.mat", cube=cube)
    assert hdf5.signature_at(path) == 512 and hdf5.is_hdf5_file(path)
    assert importers.sniff_all(path)[0].summary == "MATLAB 7.3 (HDF5) archive (scene.mat)"
    out = importers.import_data(path, out=tmp_path / "scene.npz")[1]
    np.testing.assert_array_equal(np.load(out)["hr"], cube)


@pytest.mark.parametrize(
    ("before", "found"), [(0, 0), (512, 512), (1024, 1024), (2048, 2048), (100, None), (1536, None)]
)
def test_bug_360_the_signature_is_looked_for_where_the_format_puts_it(tmp_path, before, found):
    from dlnet.importers import hdf5

    path = tmp_path / "x.mat"
    path.write_bytes(b"\0" * before + hdf5.HDF5_MAGIC + b"\0" * 20)
    assert hdf5.signature_at(path) == found
    assert hdf5.signature_at(tmp_path / "missing.mat") is None


def test_bug_360_a_file_that_cannot_be_read_has_no_signature(tmp_path, monkeypatch):
    """The reader that opens it next says why; looking for the signature does not end in a traceback."""
    import builtins

    from dlnet.importers import hdf5

    path = tmp_path / "x.mat"
    path.write_bytes(hdf5.HDF5_MAGIC)

    def refused(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(builtins, "open", refused)
    found = hdf5.signature_at(path)
    monkeypatch.undo()
    assert found is None


def test_bug_360_a_design_reads_it_as_it_reads_an_older_file(tmp_path):
    """The labels in the same file are found: as an import, the file would need --key and lose them."""
    from scipy.io import savemat

    from dlnet import importers, plugins

    gt = np.zeros((40, 40), dtype=np.uint8)
    gt[:20], gt[20:] = 1, 2
    cube = np.random.default_rng(0).random((40, 40, 6), dtype=np.float32)
    new = _bug_360_matlab(tmp_path / "new.mat", cube=cube, gt=gt)
    savemat(tmp_path / "old.mat", {"cube": cube, "gt": gt})
    for path in (new, tmp_path / "old.mat"):
        assert not importers.resolve_data(path).imported and importers.sniff_for_start(path) is None
        assert plugins.route(str(path)).name == "hsi"
        from dlnet import hsi_data

        got_cube, got_gt = hsi_data.load(str(path))[:2]
        np.testing.assert_array_equal(got_cube, cube)
        np.testing.assert_array_equal(got_gt, gt)


# ------------------------------------------------------------------ BUG-361: trainings of a benchmark that were deleted


def _bug_361_benchmark(tmp_path, name="b", status="done"):
    """A finished benchmark of three seeds with made-up scores, and the records of its trainings."""
    from types import SimpleNamespace

    from dlnet import benchmark
    from dlnet.service import ServiceError

    views, items = {}, []
    for net, base in (("original", 30.0), ("b1", 29.0)):
        for s in range(3):
            tid = f"tr-261231-10000{s}-{name}{net[-1]}00"
            both = {"score": base + s / 10, "psnr": base + s / 10, "sam": 3.0 + s / 10}
            views[tid] = {"id": tid, "status": "succeeded", "error": None, "best_val": both["score"], "seconds": 6.0,
                          "epochs_done": 3, "final": {"val": both, "test": both, "env": {"gpu": "a GPU"}}}  # fmt: skip
            items.append({"variant": net, "seed": s, "phase": "eval", "lr": 0.001, "trial": tid, "error": None, "attempts": 0})  # fmt: skip
    nets = [{"id": "original", "kind": "yours", "name": "net.py:Net", "lr": 0.001}, {"id": "b1", "kind": "baseline", "name": "edsr", "lr": 0.001}]  # fmt: skip
    folder = tmp_path / "benchmarks" / name
    folder.mkdir(parents=True)
    state = {"id": name, "status": status, "seeds": [0, 1, 2], "epochs": 3, "nets": nets, "items": items, "error": None, "created": 1.0,
             "finished": 2.0, "plugin": "hsi_sr", "task": "super_resolution", "package": "runs/a/top1", "data": "data/x.npy", "hparams": {},
             "grid": [0.001], "tune": False, "reference": {"package": "runs/a/top1", "name": "edsr"}, "metric": "PSNR", "lr_note": "", "env": {}, "slots": 1}  # fmt: skip
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")

    def get(tid):
        if tid not in views:
            raise ServiceError(f"unknown trial {tid!r}", error_id="E-NOT-FOUND")
        return dict(views[tid])

    ws = SimpleNamespace(root=tmp_path, rel=str)
    return benchmark.Benchmarks(SimpleNamespace(ws=ws, get=get)), views


@pytest.mark.regression
def test_bug_361_a_deleted_training_does_not_take_the_benchmarks_with_it(tmp_path):
    """Was: `dlnet trials delete` of one training (they are gigabytes) made `dlnet benchmark list`, the pages
    Results > Benchmarks and Results > Paper, and the finished benchmark itself end with "unknown trial"."""
    from dlnet import benchmark_suite as bsu
    from dlnet import study

    bench, views = _bug_361_benchmark(tmp_path)
    before = bench.export("b") and bench.get("b")
    report = (tmp_path / "benchmarks/b/benchmark.md").read_text(encoding="utf-8")
    methods = bsu.methods_of(bench, before, {})
    assert before["deleted"] == [] and methods[1]["test"]["sam"]["mean"] == pytest.approx(3.1)
    gone = next(iter(views))
    del views[gone]
    assert [(b["id"], b["decided"], b["total"]) for b in bench.listing()] == [("b", 6, 6)]
    after = bench.get("b")
    assert after["deleted"] == [gone]
    assert after["analysis"] == json.loads(json.dumps(before["analysis"]))  # what it found is kept
    assert "\n1 of its trainings were deleted: the numbers are those" in study.deleted_note(after)
    assert study.deleted_note(before) == study.deleted_note({**after, "status": "cancelled"}) == ""
    page = _js("pages/benchmarks.js")
    assert (
        'g.status === "done" && g.deleted.length' in page
        and "were deleted" in _en()["bench.deleted"]
    )
    views.clear()
    after = bench.get("b")
    assert len(after["deleted"]) == 6 and after["progress"] == {"decided": 6, "total": 6}
    assert bsu.methods_of(bench, after, {}) == json.loads(json.dumps(methods))  # every metric
    assert bsu.device_of(bench, after) is None
    bench.export("b")  # written again, it says the same
    assert (tmp_path / "benchmarks/b/benchmark.md").read_text(encoding="utf-8") == report
    assert bsu.methods_of(bench, bench.get("b"), {}) == json.loads(json.dumps(methods))


@pytest.mark.regression
def test_bug_361_a_benchmark_of_an_older_version_keeps_the_score_that_decides(tmp_path):
    from dlnet import benchmark_suite as bsu

    bench, views = _bug_361_benchmark(tmp_path)
    bench.export("b")
    f = tmp_path / "benchmarks/b/benchmark.json"
    old = json.loads(f.read_text(encoding="utf-8"))
    del old["scores"]
    f.write_text(json.dumps(old), encoding="utf-8")
    views.clear()
    mine = bsu.methods_of(bench, bench.get("b"), {})[0]
    assert mine["complete"] and mine["seeds"] == [0, 1, 2] and list(mine["test"]) == ["score"]
    assert mine["test"]["score"]["mean"] == pytest.approx(30.1)
    # nothing was written when it ended (it was cancelled): the reason stands where the score was
    f.unlink()
    failed = bench.get("b")["analysis"]["table"][0]["failed"]
    assert len(failed) == 3 and "was deleted" in failed[0]


@pytest.mark.regression
def test_bug_361_a_running_benchmark_trains_a_deleted_training_again(tmp_path):
    bench, views = _bug_361_benchmark(tmp_path, status="running")
    gone = next(iter(views))
    del views[gone]
    started = []

    def start(package, data, hp, **kw):
        started.append((package, hp["seed"]))
        views["tr-new"] = {"id": "tr-new", "status": "running", "error": None}
        return views["tr-new"]

    bench.trials.start = start
    assert bench.get("b")["status"] == "running" and bench.get("b")["deleted"] == []
    assert started == [("benchmarks/b/nets/original", 0)]


@pytest.mark.regression
def test_bug_361_a_study_keeps_its_results_too(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dlnet import study
    from dlnet.service import ServiceError

    bench, views = _bug_361_benchmark(tmp_path)
    st = study.Studies(SimpleNamespace(ws=bench.ws, get=bench.trials.get, cancel=None))
    folder = tmp_path / "studies" / "s"
    folder.mkdir(parents=True)
    items = [{"variant": "original", "seed": s, "trial": t, "error": None, "attempts": 0} for s, t in enumerate(views)][:3]  # fmt: skip
    state = {"id": "s", "status": "done", "seeds": [0, 1, 2], "variants": [], "items": items, "package": "p", "data": "d", "created": 1.0,
             "epochs": 1, "ranked_epochs": 1, "original": {"params": 1, "flops": 1}, "error": None, "finished": 2.0, "hparams": {}}  # fmt: skip
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    st.export("s")
    before = json.loads(json.dumps(st.get("s")["analysis"]))
    views.clear()
    assert st.listing()[0]["decided"] == 3 and st.get("s")["analysis"] == before
    # a record that cannot be read is told as what it is
    damaged = ServiceError("trial.json of x cannot be read", error_id="E-PACKAGE-INVALID")
    monkeypatch.setattr(st.trials, "get", lambda tid: (_ for _ in ()).throw(damaged))
    assert st._seen("x") == {"id": "x", "status": "deleted", "error": str(damaged)}
    state["status"] = "running"
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert st.cancel("s")["status"] == "cancelled"  # nothing left to stop, and no error


@pytest.mark.regression
def test_bug_362_new_design_does_not_call_bands_classes_and_marks_an_old_picture():
    """Was: super-resolution of PaviaU showed "Classes 103", the number of its bands. And while the parts of the
    run were worked out again, the card showed those of the settings before like current ones."""
    for name in ("pages/new.js", "pages/files.js"):
        rows = re.findall(r"^.*files\.classes.*$", _js(name), re.MULTILINE)
        assert len(rows) == 1 and 'pr.task === "classification" ? kv(' in rows[0]
    change = _js("pages/new.js", "function onOption()", "async function askTask")
    assert change.index("outdated(true)") < change.index(
        "setTimeout(again"
    )  # at once, not when it is asked for
    assert "outdated(false)" in change  # also when the question fails
    css = (Path(__file__).parents[1] / "dlnet/ui/app.css").read_text(encoding="utf-8")
    assert '.task-parts[aria-busy="true"] { opacity: .5; }' in css


@pytest.mark.regression
def test_bug_363_a_design_behind_on_every_sample_says_why_it_is_in_the_same_group():
    """Was: "behind by 0.1857 (noise 0.9711): cannot be told apart from #1; -0.1900 (95 % interval -0.3537 to
    -0.1027)": the reason, a single training, was not said. And "clearly behind" stood next to the error of one
    score, which had not decided it."""
    from dlnet import mcp_tools_explore as ex

    worse = {"diff": -0.19, "low": -0.3537, "high": -0.1027, "reliable": True, "level": 0.95, "better_on": 4,
             "worse_on": 36, "equal_on": 0, "samples": 40, "units": 40, "unit": "region tile"}  # fmt: skip
    top = {"rank": 1, "name": "a", "val_mean": 29.33, "val_noise": 0.97, "val_std": 0.004, "n_runs": 3, "group": 0}  # fmt: skip
    low = {**top, "rank": 2, "name": "b", "val_mean": 29.14, "n_runs": 1, "vs_top1": worse, "vs_above": worse}  # fmt: skip

    def facts(*rows):
        got: dict = {}
        said: list = []
        ex._explain_neighbours(rows[0], list(rows), got, said)
        return got["against_top1"], " ".join(said)

    (row,), said = facts(top, low)
    assert row["same_group"] and row["noise"] == 0.97 and "trained only once" in row["why"]
    assert row["why"] in said and "--seeds" in said
    (row,), _ = facts(top, {**low, "n_runs": 3, "val_std": 0.3})
    assert row["noise"] == 0.3 and "spread between the trainings" in row["why"]
    (row,), _ = facts(
        top, {**low, "n_runs": 3, "group": 1}
    )  # told apart: by the spread, not by 0.97
    assert row == {"rank": 2, "name": "b", "gap": 0.19, "noise": 0.004, "same_group": False, "why": None}  # fmt: skip
    (_, third), _ = facts(top, {**low, "n_runs": 3}, {**low, "rank": 3, "name": "c", "n_runs": 3})
    assert (
        "between" in third["why"]
    )  # neither neighbour of the one between them is told apart from it
    # the interval holds 0, or an older run has none: nothing to explain
    (row,), said = facts(top, {**low, "vs_top1": {**worse, "high": 0.1}, "vs_above": None})
    assert row["why"] is None and row["noise"] == 0.97 and "same indistinguishable group" in said
    page = _js("pages/run.js", "function whyCard", "async function loadExplain")
    assert "facts.against_top1" in page and "x.why" in page and "val_noise || 0" not in page


@pytest.mark.regression
def test_bug_364_too_few_samples_for_a_verdict_are_named_on_the_run_page():
    """Was: "The top-1 does not clearly beat the best classical baseline" for a split with one validation picture,
    "Validation, #1 minus non_local_means:" with nothing behind it, and "—" for every design. The leaderboard
    named the reason, the page did not."""
    from dlnet import mcp_tools_explore as ex
    from dlnet import paired

    one = {"diff": -0.07, "low": None, "high": None, "reliable": False, "level": 0.95, "better_on": 0,
           "worse_on": 1, "equal_on": 0, "samples": 1, "units": 1, "unit": "image"}  # fmt: skip
    row = {"rank": 1, "name": "a", "val_mean": 27.55, "val_noise": 6.1, "val_std": 0.09, "n_runs": 3, "group": 0}  # fmt: skip
    got: dict = {}
    said: list = []
    ex._explain_neighbours(row, [row, {**row, "rank": 2, "name": "b", "vs_top1": one, "vs_above": one}], got, said)  # fmt: skip
    why = got["against_top1"][0]["why"]
    assert (
        why
        == f"they can be compared on 1 independent image only, and {paired.MIN_UNITS} are needed"
    )
    assert why in " ".join(said)
    many = {**one, "units": 4, "unit": "region tile", "samples": 4, "low": -0.1, "high": -0.01}
    assert "on 4 independent region tiles only" in ex._apart(row, {**row, "rank": 2}, many)["why"]
    assert ex._apart(row, {**row, "rank": 2, "group": 1}, one)["why"] is None

    rule = _js("scores.js", "export function verdictKey", "\n}")
    assert 'return "few"' in rule and "leaky_split" in rule and "test_optimistic" in rule
    line = _js("scores.js", "export function verdictLine", "\n}")
    assert 't("run.few"' in line and "Math.min(" in line and "v.paired.test" in line
    page = _js("pages/run.js")
    assert 'few: " warn"' in page  # the box of the verdict has a colour for it
    # a difference without an interval is still a difference
    assert 't("run.pair.bare"' in _js("pages/run.js", "export function pairedText", "\n}")
    cell = _js("scores.js", "export function vsCell", "\n}")
    assert "p.diff === null" in cell and "p.low === null" in cell
    words = _en()
    assert f"at least {paired.MIN_UNITS} independent samples" in words["run.few"] and "{u}" in words["run.few"]  # fmt: skip
    assert f"of the {paired.MIN_UNITS} independent samples" in words["run.pair.few"]


@pytest.mark.regression
def test_bug_365_a_check_before_the_first_run_does_not_say_that_the_data_changed(thesis):
    """Was: `data_changed: E001, logged -` from `dlnet exp check` for an experiment that had not run yet: the
    merged result it looks at has the row as if it had landed."""
    from dlnet import exp

    started = exp.start(thesis, "wider")
    report = exp.check(thesis, started["id"])
    step = report["steps"][2]
    assert step["name"] == "project_check"
    assert [w for w in step["details"]["warnings"] if w["kind"] == "data_changed"] == []


@pytest.mark.regression
def test_bug_366_the_start_of_an_experiment_names_a_baseline_that_is_not_on_main(thesis, capsys):
    """Was: only `dlnet exp validate`, after the training, said that the finished baseline is still on `dev`."""
    from dlnet import exp_service
    from dlnet.exp import verdict
    from dlnet.project import experiments, explog

    assert (
        verdict.waiting_baseline(thesis) == ""
    )  # nothing is finished anywhere: a first experiment
    experiments.new_experiment(thesis, "baseline")
    log = thesis / "experiments" / "LOG.md"
    explog.update_row(log, "E001", status="done", result="val_acc=0.9000; seeds=3")
    git = _git_in(thesis)
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    note = exp_service.start(thesis, {"hypothesis": "wider"})["note"]
    assert "E001 is finished on dev" in note and "`git switch main`, then `git merge dev`" in note
    assert "dlnet exp update E002" in note
    rows = explog.split(git("show", "main:experiments/LOG.md"))[1]
    with pytest.raises(
        verdict.ExpError, match="E001 cannot be the baseline yet: the log of main has no finished"
    ):
        verdict.choose_baseline(thesis, rows, "E002", "wider", "val_acc", "max", "E001")
    assert "said(r.id, r.note)" in _js("pages/project_exp.js")
    assert cli.main(["exp", "start", "deeper", "--repo", str(thesis)]) == 0
    said = capsys.readouterr().out
    assert "note: main has no finished experiment to compare with" in said and "update E003" in said
    git("switch", "-q", "main")
    git("merge", "-q", "dev")
    assert "note" not in exp_service.start(thesis, {"hypothesis": "wider again"})
    assert cli.main(["exp", "start", "deeper again", "--repo", str(thesis)]) == 0
    assert "note:" not in capsys.readouterr().out
