"""`dlnet design --diffusion-steps N` on an HSI super-resolution cube: candidates, budget counting,
the head-to-head with the best non-diffusion model, the report, and the exported package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import cli, diffusion, export, hparams, inference, plan, search
from dlnet.cli_util import CliError
from dlnet.plugins.hsi_sr import HSISuperResolutionPlugin
from dlnet.zoo import cost, families

PLUGIN = HSISuperResolutionPlugin()


def scene(h=32, w=32, bands=4, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    pats = np.stack(
        [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
    )
    cube = np.einsum("khw,kb->hwb", pats, rng.random((3, bands))) + 0.05 * rng.random((h, w, bands))
    return (cube - cube.min()).astype(np.float32)


def args(path, steps=4, **kw):
    a = {"data": str(path), "cube_key": None, "scale": 2, "sr_patch": 16, "degrade": "bicubic",
         "seed": 0, "diffusion_steps": steps}  # fmt: skip
    return types.SimpleNamespace(**{**a, **kw})


@pytest.fixture
def cube_file(tmp_path):
    np.savez(tmp_path / "scene.npz", hr=scene())
    return tmp_path / "scene.npz"


@pytest.fixture
def data(cube_file):
    return PLUGIN.prepare(args(cube_file))


# ------------------------------------------------------------------------------ the plugin


def test_prepare_and_profile_carry_the_number_of_sampling_steps(cube_file):
    assert PLUGIN.prepare(args(cube_file, steps=0))["diffusion_steps"] == 0
    d = PLUGIN.prepare(args(cube_file, steps=6))
    assert d["diffusion_steps"] == 6 and PLUGIN.profile(d)["diffusion_steps"] == 6
    assert "diffusion_steps" not in PLUGIN.profile(PLUGIN.prepare(args(cube_file, steps=0)))


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"steps": 5, "task": "fusion"}, "task super_resolution only"),
        ({"steps": 1001}, "between 0 and 1000"),
        ({"steps": -1}, "between 0 and 1000"),
    ],
)
def test_prepare_refuses_what_diffusion_cannot_do(cube_file, kw, match):
    with pytest.raises(CliError, match=match):
        PLUGIN.prepare(args(cube_file, **kw))


def test_generate_adds_diffusion_candidates_only_when_asked(data):
    prof = PLUGIN.profile(data)
    plain = PLUGIN.generate({k: v for k, v in prof.items() if k != "diffusion_steps"}, 1, 0)
    assert not any(c.get("diffusion") for c in plain)
    cands = PLUGIN.generate(prof, 2, 0)
    dif = [c for c in cands if c.get("diffusion")]
    assert {c["family"] for c in dif} == set(families.HSI_DIFFUSION)
    assert len(dif) == len(set(families.HSI_DIFFUSION)) * 2 or len(dif) > len(
        families.HSI_DIFFUSION
    )
    for c in dif:
        assert c["diffusion"] == {"steps": 4} and c["head"] == "dense" and c["scale"] == 2
        assert c["input"] == {"kind": "map", "dims": [2 * 4 + 1, 16, 16]}  # packed, high-resolution
        assert c["params"] <= prof["max_params"] and c["wd"] == 0.0
        m = PLUGIN.build_model(c, data["in_dim"], data["out_dim"])
        assert m(torch.randn(2, 9, 16, 16)).shape == (2, 4, 16, 16)


def test_generate_skips_grids_a_family_cannot_take_and_models_over_the_limit(cube_file):
    d = PLUGIN.prepare(
        args(cube_file, sr_patch=10)
    )  # a 10x10 high-resolution tile: DiT patch 4 does not fit
    prof = PLUGIN.profile(d)
    cands = PLUGIN.generate(prof, 8, 0)
    assert all(c["patch"] == 2 for c in cands if c["family"] == "dit_sr")
    prof["max_params"] = 1  # nothing fits
    assert not [c for c in PLUGIN.generate(prof, 2, 0) if c.get("diffusion")]


def test_the_cost_model_costs_the_packed_input_and_limits_the_sampling_flops(data):
    from dlnet import design_run

    cands = [c for c in PLUGIN.generate(PLUGIN.profile(data), 1, 0) if c.get("diffusion")]
    a = types.SimpleNamespace(max_flops=None, max_vram=None, max_params=None)
    kept = design_run._apply_cost_model(PLUGIN, data, [dict(c) for c in cands], a)
    assert len(kept) == len(cands)
    for c in kept:
        assert c["flops_sampling"] == c["flops"] * 4 and c["flops"] > 0
    cut = types.SimpleNamespace(max_flops=str(int(min(c["flops_sampling"] for c in kept) / 2)),
                                max_vram=None, max_params=None)  # fmt: skip
    assert design_run._apply_cost_model(PLUGIN, data, [dict(c) for c in cands], cut) == []
    over_one_forward = types.SimpleNamespace(max_flops=str(int(max(c["flops"] for c in kept) * 2)),
                                             max_vram=None, max_params=None)  # fmt: skip
    # one forward fits, `steps` of them (what one cube costs) does not
    assert len(
        design_run._apply_cost_model(PLUGIN, data, [dict(c) for c in cands], over_one_forward)
    ) < len(cands)
    assert cost.parse_size("2M") == 2e6


def test_hyperparameter_estimation_leaves_a_diffusion_model_alone(data):
    cfg = next(c for c in PLUGIN.generate(PLUGIN.profile(data), 1, 0) if c.get("diffusion"))
    r = {"cfg": cfg, "val_mean": 40.0, "val_std": 0.1, "n_seeds": 3, "epochs": 4}
    out = hparams.refine([r], data, PLUGIN.build_model, time.time() + 1e6, mode="on")
    assert out[0]["hparams"]["skipped"] == "diffusion" and out[0]["cfg"] is cfg


# ---------------------------------------------------------------------------- the budget planner


class _Tr:
    epochs_done = 0

    def __init__(self, ev):
        self.ev = ev

    def eval_cost(self, split="va"):
        return self.ev


def test_the_pace_counts_the_sampling_cost_of_scoring_in_both_budget_modes(monkeypatch):
    from dlnet import clock

    pace = search.Pace()
    tr = _Tr(ev=7.0)
    monkeypatch.setattr(clock, "mode", lambda: "work")
    assert pace.cost({}, 4, tr) == 4.0 + 7.0 and pace.cost({}, 4, _Tr(0.0)) == 4.0
    assert pace.cost({}, 4) == 4.0 and pace.cost({}, 0, tr) == 0.0
    monkeypatch.setattr(clock, "mode", lambda: "time")
    tr.epochs_done, tr.seconds = 2, 10.0
    assert pace.cost({}, 4, tr) == 4 * 5.0 + 7.0


def test_a_budgeted_search_pays_for_sampling_in_the_rungs():
    plain = plan.estimate_rungs(10, 1.0, 120.0, (4, 12, 30), 2)
    paid = plan.estimate_rungs(10, 1.0, 120.0, (4, 12, 30), 2, eval_seconds=20.0)
    assert (
        plain[0]["candidates"] > paid[0]["candidates"]
    )  # scoring 20 s per candidate and rung leaves fewer


def test_plan_reports_the_evaluation_time_of_a_diffusion_design(cube_file, tmp_path, capsys):
    save = tmp_path / "plan.json"
    assert cli.main(["plan", "--data", str(cube_file), "--budget", "60s", "--zoo", "0", "--per-family", "1",
                     "--sr-patch", "16", "--diffusion-steps", "6", "--threads", "1", "--save", str(save)]) == 0  # fmt: skip
    p = json.loads(save.read_text())
    assert p["timing"]["sec_per_evaluation_mean"] > 0
    assert "one evaluation (sampling the validation split)" in capsys.readouterr().out
    assert cli.main(["plan", "--data", str(cube_file), "--budget", "60s", "--zoo", "0", "--per-family", "1",
                     "--sr-patch", "16", "--threads", "1", "--save", str(save)]) == 0  # fmt: skip
    assert json.loads(save.read_text())["timing"]["sec_per_evaluation_mean"] == 0.0
    assert "one evaluation" not in capsys.readouterr().out
    assert plan._probe({"family": "x"}, {}, lambda *a: None) is None


def test_plan_in_epochs_counts_the_evaluation_in_epochs(cube_file, tmp_path):
    save = tmp_path / "plan.json"
    assert cli.main(["plan", "--data", str(cube_file), "--budget", "40ep", "--zoo", "0", "--per-family", "1",
                     "--sr-patch", "16", "--diffusion-steps", "6", "--threads", "1", "--save", str(save)]) == 0  # fmt: skip
    assert json.loads(save.read_text())["budget"]["mode"] == "epochs"


# ------------------------------------------------------------------------ the head-to-head


def _cand(data, fam, diffusion_cfg=None):
    prof = PLUGIN.profile(data)
    if diffusion_cfg:
        return next(c for c in PLUGIN.generate(prof, 1, 0) if c["family"] == fam)
    return next(c for c in PLUGIN.generate({k: v for k, v in prof.items() if k != "diffusion_steps"}, 1, 0)
                if c["family"] == fam)  # fmt: skip


def _results(data):
    reg, dif = _cand(data, "srcnn"), _cand(data, "ddpm_resnet", True)
    return (
        reg,
        dif,
        [{"cfg": reg, "epochs": 2, "val_mean": 44.0}, {"cfg": dif, "epochs": 2, "val_mean": 20.0}],
    )


def _fake_runs(psnr_d, psnr_b, sam_d=1.0, sam_b=1.0):
    """eval_runs stand-in: the diffusion cfg scores psnr_d per run, the baseline psnr_b."""

    def fake(
        cfg,
        folds,
        build_fn,
        epochs,
        n_runs,
        deadline,
        first=None,
        cache=None,
        run_cost=0.0,
        failed=None,
        ran=None,
        samples=None,
    ):
        scores, sam = (psnr_d, sam_d) if cfg.get("diffusion") else (psnr_b, sam_b)
        if ran is not None:
            ran.extend(range(len(scores)))
        vals = list(scores[:n_runs])
        tests = [
            {"psnr": v, "sam": sam, "ssim": 0.9, "ergas": 1.0, "rmse": 0.1, "score": v}
            for v in vals
        ]
        return vals, tests, 1.5, 1

    return fake


def test_compare_is_none_without_diffusion_candidates_and_refuses_without_a_baseline(data):
    _reg, _dif, results = _results(data)
    assert (
        search.compare_diffusion(results[:1], {}, [data], PLUGIN.build_model, time.time() + 1e6)
        is None
    )
    out = search.compare_diffusion(results[1:], {}, [data], PLUGIN.build_model, time.time() + 1e6)
    assert out["status"] == "skipped" and "no baseline" in out["reason"]


def test_compare_skips_when_one_diffusion_run_does_not_fit_the_budget(data, monkeypatch):
    from dlnet import clock

    _, _, results = _results(data)
    monkeypatch.setattr(clock, "fits", lambda cost, deadline: False)
    out = search.compare_diffusion(results, {}, [data], PLUGIN.build_model, 1.0)
    assert out["status"] == "skipped" and "budget" in out["reason"] and out["epochs"] == 2


@pytest.mark.parametrize(
    "d,b,verdict",
    [
        ([30.0, 30.1, 29.9], [40.0, 40.1, 39.9], "baseline better"),
        ([48.0, 48.1, 47.9], [40.0, 40.1, 39.9], "diffusion better"),
        ([40.2, 40.1, 40.3], [40.0, 40.1, 39.9], "no difference beyond the noise"),
    ],
)
def test_compare_gives_the_verdict_the_numbers_support(data, monkeypatch, d, b, verdict):
    _reg, _dif, results = _results(data)
    monkeypatch.setattr(search, "eval_runs", _fake_runs(d, b, sam_d=2.0, sam_b=1.0))
    out = search.compare_diffusion(results, {}, [data], PLUGIN.build_model, time.time() + 1e6)
    assert out["status"] == "compared" and out["verdict"] == verdict and out["runs"] == 3
    assert out["diffusion"]["family"] == "ddpm_resnet" and out["baseline"]["family"] == "srcnn"
    assert out["steps"] == 4 and out["epochs"] == 2
    assert out["psnr_test_diff"] == pytest.approx(np.mean(d) - np.mean(b), abs=1e-3)
    assert (
        out["sam_test_diff"] == 1.0 and out["noise_test"] >= out["diffusion"]["test"]["psnr"]["std"]
    )
    assert out["paired_test_psnr"]["n"] == 3
    md = "\n".join(export._diffusion_md(out))
    assert (
        verdict in md and "DDIM samples of 4 steps" in md and "ddpm_resnet" in md and "srcnn" in md
    )


def test_compare_with_fewer_than_three_runs_is_only_indicative(data, monkeypatch):
    _, _, results = _results(data)
    monkeypatch.setattr(search, "eval_runs", _fake_runs([48.0, 48.1], [40.0, 40.1]))
    out = search.compare_diffusion(
        results, {}, [data], PLUGIN.build_model, time.time() + 1e6, runs=2
    )
    assert out["runs"] == 2 and out["verdict"] == "indicative only: fewer than 3 runs"


def test_compare_uses_the_best_rung_one_diffusion_candidate_when_none_reached_the_end(
    data, monkeypatch
):
    reg, dif, results = _results(data)
    other = _cand(data, "adaln_net", True)
    monkeypatch.setattr(search, "eval_runs", _fake_runs([41.0, 41.1, 40.9], [40.0, 40.1, 39.9]))
    trace = {"rung1": [(reg, 44.0), (other, 10.0), (dif, 12.0)]}
    out = search.compare_diffusion(
        results[:1], trace, [data], PLUGIN.build_model, time.time() + 1e6
    )
    assert (
        out["diffusion"]["family"] == "ddpm_resnet"
    )  # the better of the two diffusion rung-1 scores


def test_compare_reports_a_side_that_never_finished(data, monkeypatch):
    _, _, results = _results(data)

    def broken(side):
        good = _fake_runs([40.0, 40.1, 40.2], [40.0, 40.1, 40.2])

        def fake(cfg, *a, **k):
            if bool(cfg.get("diffusion")) == (side == "diffusion"):
                k["failed"].append({"run": 0, "error": "boom"})
                return [], [], 0.0, 0
            return good(cfg, *a, **k)

        return fake

    for side in ("diffusion", "baseline"):
        monkeypatch.setattr(search, "eval_runs", broken(side))
        out = search.compare_diffusion(results, {}, [data], PLUGIN.build_model, time.time() + 1e6)
        assert out["status"] == "skipped" and out["reason"].startswith(f"{side}: no run finished")


def test_compare_trains_for_real_on_a_tiny_split(data):
    _, _, results = _results(data)
    out = search.compare_diffusion(
        results, {}, [data], PLUGIN.build_model, time.time() + 1e6, runs=3
    )
    assert out["status"] == "compared" and out["diffusion"]["test"]["psnr"]["mean"] > 0
    assert len(out["baseline"]["test"]["psnr"]["runs"]) == 3  # one run per seed, on the same split


def test_the_report_says_when_the_comparison_did_not_run():
    md = "\n".join(export._diffusion_md({"status": "skipped", "reason": "budget: too slow"}))
    assert "Not compared: budget: too slow" in md
    assert export._extras_md({"diffusion": {"status": "skipped", "reason": "x"}})[0].startswith(
        "\n## Diffusion"
    )


# ------------------------------------------------------------------------------ the design


def test_design_runs_the_comparison_and_reports_it(cube_file, tmp_path):
    out = tmp_path / "out"
    assert cli.main(["design", "--data", str(cube_file), "--budget", "40", "--topk", "1", "--sr-patch", "16",
                     "--per-family", "1", "--zoo", "0", "--evolve", "0", "--diffusion-steps", "3",
                     "--no-proxies", "--threads", "1", "--out", str(out)]) == 0  # fmt: skip
    dc = json.loads((out / "leaderboard.json").read_text())["diffusion"]
    assert dc["status"] in ("compared", "skipped")
    if dc["status"] == "compared":
        assert (
            dc["steps"] == 3
            and dc["runs"] >= 1
            and dc["diffusion"]["family"] in families.HSI_DIFFUSION
        )
    assert (
        "## Diffusion against the best non-diffusion model" in (out / "leaderboard.md").read_text()
    )


# ---------------------------------------------------------------------- predict and the package


def _meta(scale=2):
    return {"task": "super_resolution", "diffusion": {"steps": 3},
            "preprocess": {"type": "hsi_sr", "lo": 0.0, "hi": 1.0, "scale": scale, "tile": 4, "bands": 3}}  # fmt: skip


def test_inference_samples_with_its_own_generator_and_says_how_many_steps(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(diffusion.__file__).rsplit("/", 1)[0]
    )  # the package's flat imports
    cfg = {"family": "adaln_net", "width": 16, "depth": 1, "dropout": 0.0, "scale": 2}
    families.complete(cfg, "hsi_diffusion", (7, 12, 10), 3)
    torch.manual_seed(0)
    model = PLUGIN.build_model(cfg, 3, 3).eval()
    for p in model.modules():
        if isinstance(p, torch.nn.Conv2d):
            torch.nn.init.normal_(p.weight, std=0.1)
    np.save(tmp_path / "lr.npy", np.random.default_rng(0).random((6, 5, 3)).astype(np.float32))
    c = {"data": {"cube_key": None}}
    X = inference.prepare_input(_meta(), c, str(tmp_path / "lr.npy"))
    a = inference.predict(model, _meta(), X, seed=1)
    assert a.shape == (12, 10, 3)
    assert np.array_equal(a, inference.predict(model, _meta(), X, seed=1))
    assert not np.array_equal(a, inference.predict(model, _meta(), X, seed=2))
    assert not np.array_equal(a, inference.predict(model, _meta(), X, seed=1, steps=1))
    assert inference.diffusion_steps(_meta()) == 3 and inference.diffusion_steps(_meta(), 5) == 5
    assert np.array_equal(
        inference.predict_file(model, _meta(), c, str(tmp_path / "lr.npy"), seed=1), a
    )
    assert (
        a.min() >= 0.0 and a.max() <= 1.0
    )  # clamped back to the data range (then rescaled by lo/hi)


@pytest.mark.e2e
def test_an_exported_diffusion_package_stands_alone_and_repeats_with_the_seed(tmp_path):
    np.savez(tmp_path / "scene.npz", hr=scene(48, 48, 4))
    data = PLUGIN.prepare(args(tmp_path / "scene.npz", steps=3))
    prof = PLUGIN.profile(data)
    cands = [c for c in PLUGIN.generate(prof, 1, 0) if c["family"] == "ddpm_resnet"]
    res = search.run_search(data, cands, time.time() + 300, 1, PLUGIN.build_model, rungs=(1, 2),
                            seeds=2, log=lambda *_: None)  # fmt: skip
    export.export(
        tmp_path / "out",
        PLUGIN,
        data,
        prof,
        search.select_topk(res, 1),
        PLUGIN.reference(data),
        seed=0,
    )
    pkg = next((tmp_path / "out").glob("top1_*"))
    cfg = json.loads((pkg / "config.yaml").read_text())
    assert cfg["arch"]["diffusion"] == {"steps": 3} and (pkg / "diffusion.py").exists()
    assert (
        "--seed" in (pkg / "predict.py").read_text() and "DDIM" in (pkg / "predict.py").read_text()
    )
    run = lambda *a, **k: subprocess.run([sys.executable, *a], cwd=pkg, capture_output=True, text=True,
                                         check=False, **k)  # fmt: skip
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    assert r.returncode == 0, r.stdout[-800:]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = run(
        "train.py", "--data", str(tmp_path / "scene.npz"), "--epochs", "2", "--seed", "0", env=env
    )
    assert r.returncode == 0 and "test:" in r.stdout, r.stderr[-800:]
    w1 = torch.load(pkg / "model.pt", map_location="cpu", weights_only=True)
    r = run(
        "train.py", "--data", str(tmp_path / "scene.npz"), "--epochs", "2", "--seed", "0", env=env
    )
    assert r.returncode == 0, r.stderr[-800:]
    w2 = torch.load(pkg / "model.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(w1[k], w2[k]) for k in w1), "same seed, other weights"
    np.save(tmp_path / "lr.npy", scene(20, 12, 4))

    def predict(seed):
        r = run(
            "predict.py",
            "--data",
            str(tmp_path / "lr.npy"),
            "--out",
            str(tmp_path / f"sr{seed}.npy"),
            "--seed",
            str(seed),
            "--steps",
            "2",
        )
        assert r.returncode == 0, r.stderr[-800:]
        assert "2 DDIM steps" in r.stdout
        return np.load(tmp_path / f"sr{seed}.npy")

    a, b, c = predict(0), predict(0), predict(1)
    assert a.shape == (40, 24, 4) and np.array_equal(a, b) and not np.array_equal(a, c)
    assert (
        run("predict.py", "--data", str(tmp_path / "lr.npy"), "--export", "m.pt2").returncode != 0
    )


# ------------------------------------------- every caller that trains or scores a design's Top-K


@pytest.fixture
def diffusion_only(monkeypatch):
    """The plugin proposes one diffusion family only, so the Top-K is a diffusion package."""
    real = HSISuperResolutionPlugin.generate

    def generate(self, prof, *a, **k):
        return [c for c in real(self, prof, *a, **k) if c["family"] == "ddpm_resnet"][:1]

    monkeypatch.setattr(HSISuperResolutionPlugin, "generate", generate)


def _design_argv(tmp_path, *extra):
    np.savez(tmp_path / "scene.npz", hr=scene(32, 32, 4))
    return ["design", "--data", str(tmp_path / "scene.npz"), "--plugin", "hsi_sr", "--scale", "2",
            "--sr-patch", "16", "--diffusion-steps", "2", "--budget", "8ep", "--rungs", "1,2",
            "--topk", "1", "--zoo", "0", "--evolve", "0", "--no-proxies", "--seed", "0",
            "--out", str(tmp_path / "o"), *extra]  # fmt: skip


def test_finalize_retrains_a_diffusion_topk_with_its_diffusion_block(
    tmp_path, diffusion_only, capsys
):
    """`--final-share` used to retrain it as a plain regression network ("retrain failed")."""
    assert cli.main(_design_argv(tmp_path, "--final-share", "0.4")) == 0
    cap = capsys.readouterr()
    out = cap.out + cap.err
    assert "retrain failed" not in out and "[final]" in out, out[-1500:]
    top = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"][0]
    assert top["final_train"]["epochs"] > 0 and "psnr" in top["final_train"]["test"]


def test_the_generated_notebook_trains_and_reloads_a_diffusion_package(tmp_path, diffusion_only):
    """Its cells run on a design that contains a diffusion package: train(), then evaluate_saved()
    on the trained weights (a plain Trainer cannot score a diffusion model)."""
    from dlnet import notebook

    assert cli.main(_design_argv(tmp_path)) == 0
    out = tmp_path / "o"
    assert '"diffusion")' in notebook.baselines.HELPERS  # one package at a time
    code = notebook.script(out / "baselines.ipynb").replace("EPOCHS = None", "EPOCHS = 2")
    run = tmp_path / "run.py"
    run.write_text(
        "try:\n    import matplotlib\n    matplotlib.use('Agg')\nexcept ImportError:\n    pass\n"
        + code
    )
    env = {**os.environ, "DLNET_NO_INSTALL": "1", "OMP_NUM_THREADS": "2"}
    r = subprocess.run([sys.executable, str(run)], cwd=out, capture_output=True, text=True,
                       env=env, check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr[-2500:]
    assert "test {" in r.stdout and "psnr" in r.stdout, r.stdout[-1500:]


@pytest.mark.parametrize("how", ["offspring", "motifs"])
def test_children_of_a_diffusion_network_stay_diffusion_networks(data, how):
    """A child lost the keys that make its parent a diffusion network: it was fed the
    low-resolution cube instead of the packed input and failed on its first batch, so evolution
    did nothing for a design whose best networks were diffusion ones."""
    from dlnet import clock
    from dlnet.zoo import motifs, space

    prof = PLUGIN.profile(data)
    cands = [c for c in PLUGIN.generate(prof, 1, 0) if c.get("spec")]
    dif = [c for c in cands if c.get("diffusion")]
    parents = [
        *dif,
        *[c for c in cands if not c.get("diffusion")][:4],
    ]  # a real population has both
    assert len(parents) == len(dif) + 4
    if how == "offspring":
        kids = space.offspring(parents, 12, 0, prof["max_params"])
    else:
        lib = motifs.Library()
        for c in parents:
            lib.add_spec(c["spec"], 1.0)
        kids = space.motif_children(parents, 12, 0, prof["max_params"], lib)
    mine = [k for k in kids if k["input"]["dims"] == [9, 16, 16]]
    rest = [k for k in kids if k["input"]["dims"] == [4, 8, 8]]
    assert mine and rest and len(mine) + len(rest) == len(kids)
    assert all(k["diffusion"] == {"steps": 4} and k["scale"] == 2 for k in mine)
    assert all(k["head"] == "dense" for k in mine)
    assert all("diffusion" not in k and k["head"] == "sr2" for k in rest)
    trace = {}
    search.run_search(data, kids, clock.now() + 600, 1, PLUGIN.build_model, rungs=(1,), seeds=1,
                      trace=trace, log=lambda *_: None)  # fmt: skip
    assert trace["failed"] == [] and len(trace["rung1"]) == len(kids)
