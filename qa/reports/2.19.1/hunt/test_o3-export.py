"""Failing tests of hunter `o3-export` (DLNet 2.19.1): one function per finding of o3-export.md.

python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o3-export.py
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from dlnet import cli, core, export, inference, manifest, plugins, search, standalone, zoo
from dlnet.zoo import families

FAST = ["--topk", "1", "--per-family", "1", "--zoo", "2", "--evolve", "0", "--threads", "1",
        "--no-builtin-meta"]  # fmt: skip


def _csv(path, n=300):
    X = np.random.default_rng(0).normal(size=(n, 4))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    rows = [",".join(f"{v:.5f}" for v in r) + f",{k}" for r, k in zip(X, y, strict=True)]
    path.write_text("a,b,c,d,y\n" + "\n".join(rows))
    return y


def _export(csv, out, acts=("selu", "mish")):
    """Real packages of RealMLP networks that differ in the activation only (same weight shapes)."""
    X, y, _ = core.load_csv(str(csv), "y")
    d = core.prepare(X, y, "classification")
    cands = []
    for act in acts:
        c = {"family": "realmlp", "width": 64, "depth": 2, "dropout": 0.0, "act": act,
             "lr": 1e-2, "wd": 1e-4, "batch": 32}  # fmt: skip
        families.complete(c, "tabular", (d["in_dim"],), d["out_dim"])
        c["params"] = families.count_params(c)
        cands.append(c)
    res = search.run_search(d, cands, time.time() + 600, len(acts), zoo.build_model, rungs=(1,),
                            seeds=1, log=lambda *_: None)  # fmt: skip
    score = {"score": 0.5, "accuracy": 0.5, "balanced_accuracy": 0.5}
    ref = [{"name": "m", "seconds": 0, "va": score, "te": score}]
    chosen = search.select_topk(res, len(acts))
    export.export(out, plugins.get_plugin("tabular"), d, {"n_features": 4}, chosen, ref, 0)
    return sorted(out.glob("top[12]_realmlp"))


def _run(*args, cwd):
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          timeout=300, check=False)  # fmt: skip


def _gan_npz(path, shape=(40, 8, 8)):
    np.savez(path, X=np.random.default_rng(0).normal(size=shape).astype("float32"))
    return path


def _unfold_npz(path):
    r = np.random.default_rng(0)
    A = r.normal(size=(20, 40)) / 20**0.5
    X = r.normal(size=(300, 40)) * (r.random((300, 40)) < 0.1)
    np.savez(path, A=A, X=X, Y=X @ A.T + 0.01 * r.normal(size=(300, 20)))
    return path


def test_01_two_packages_in_one_python_keep_their_own_network(tmp_path):
    """Was: inference.load(top2) after inference.load(top1) built top1's network (sys.modules["model"])
    and put top2's weights in it: other predictions, without a word."""
    _csv(tmp_path / "t.csv")
    a, b = _export(tmp_path / "t.csv", tmp_path / "o")
    for p in (a, b):
        r = _run(p / "train.py", "--data", tmp_path / "t.csv", "--target", "y", "--epochs", "40", cwd=tmp_path)  # fmt: skip
        assert r.returncode == 0, r.stderr[-800:]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import inference\n"
        "for p in sys.argv[3:]:\n"
        "    m, meta, cfg = inference.load(p)\n"
        "print(''.join(map(str, inference.predict_file(m, meta, cfg, sys.argv[2]))))\n"
    )
    after_a = _run("-c", code, a, tmp_path / "t.csv", a, b, cwd=tmp_path)
    alone = _run("-c", code, b, tmp_path / "t.csv", b, cwd=tmp_path)
    assert after_a.returncode == 0 and alone.returncode == 0, after_a.stderr[-800:]
    assert after_a.stdout == alone.stdout


def test_02_a_new_design_keeps_the_files_of_the_user(tmp_path):
    """Was: a second run into the same --out deleted every file and folder named top<digit>*_*."""
    _csv(tmp_path / "t.csv")
    out = tmp_path / "o"
    _export(tmp_path / "t.csv", out)
    (out / "top10_genes.csv").write_text("mine")
    (out / "top1_my_analysis").mkdir()
    (out / "top1_my_analysis" / "notes.txt").write_text("mine")
    _export(tmp_path / "t.csv", out)
    assert (out / "top10_genes.csv").exists() and (out / "top1_my_analysis" / "notes.txt").exists()


def test_03_seeds_n_with_a_proxy_stage_that_ran_out_of_time(tmp_path, monkeypatch):
    """Was: KeyError in _select_seeds when the proxy stage stopped after exactly N candidates."""
    from dlnet import proxies

    _csv(tmp_path / "t.csv")
    calls, real = [], proxies.score

    def slow(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            time.sleep(1.6)  # over the 10 % share of a 15 s budget
        return real(*a, **k)

    monkeypatch.setattr(proxies, "score", slow)
    argv = ["design", "--data", str(tmp_path / "t.csv"), "--target", "y", "--out",
            str(tmp_path / "o"), "--budget", "15s", "--seeds", "3", "--seed-order", "random", *FAST]  # fmt: skip
    assert cli.main(argv) == 0
    assert len(calls) == 3


def test_04_the_exported_graph_takes_any_number_of_samples(tmp_path):
    """Was: model.pt2 accepted batches of exactly 2 rows (the size of the example input)."""
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)).eval()
    inference.export(m, torch.randn(2, 4), tmp_path / "m.pt2")
    graph = torch.export.load(str(tmp_path / "m.pt2")).module()
    x = torch.randn(5, 4)
    torch.testing.assert_close(graph(x), m(x))


def test_05_standalone_keeps_the_package_runnable(tmp_path):
    """Was: `dlnet standalone PKG` rewrote model.py and removed zoo/ but left the old manifest, so
    trials, sweeps, dlnet_train and dlnet_predict refused the package."""
    import shutil
    from pathlib import Path

    _csv(tmp_path / "t.csv")
    pkg = _export(tmp_path / "t.csv", tmp_path / "o", acts=("selu",))[0]
    src = Path(standalone.__file__).parent  # as an old version exported it: interpreter + zoo/
    shutil.copy(src / "zoo_model.py", pkg / "model.py")
    shutil.copytree(src / "zoo", pkg / "zoo", ignore=shutil.ignore_patterns("__pycache__"))
    manifest.seal(pkg)
    assert manifest.problems(pkg) == []
    assert cli.main(["standalone", str(pkg)]) == 0
    assert manifest.problems(pkg) == []


def test_06_the_size_limits_hold_for_fusion(tmp_path):
    """Was: --max-params / --max-flops / --max-vram were ignored without a word for --task fusion."""
    yy, xx = np.mgrid[:64, :64]
    cube = np.stack([0.5 + 0.4 * np.sin(xx / (5 + b)) * np.cos(yy / 7) for b in range(8)], -1)
    np.save(tmp_path / "c.npy", cube.astype("float32"))
    argv = ["design", "--data", str(tmp_path / "c.npy"), "--plugin", "hsi_sr", "--task", "fusion",
            "--sr-patch", "8", "--max-params", "100", "--out", str(tmp_path / "o"), "--budget", "6ep",
            "--no-proxies", *FAST]  # fmt: skip
    with contextlib.suppress(SystemExit):  # E-NO-CANDIDATE-LIMITS is the right answer
        cli.main(argv)
    board = tmp_path / "o" / "leaderboard.json"
    params = [r["params"] for r in json.loads(board.read_text())["top_k"]] if board.exists() else []
    assert all(p <= 100 for p in params), params


@pytest.mark.parametrize("command", ["gan", "unfold"])
def test_07_a_failed_write_keeps_the_old_result(tmp_path, monkeypatch, command):
    """Was: the old leaderboard and packages were deleted before the new ones were written; a full
    disk left half a folder, which the next run refused as "not a DLNet output"."""
    from dlnet import gan_run, unfold_run

    make, mod = {"gan": (_gan_npz, gan_run), "unfold": (_unfold_npz, unfold_run)}[command]
    opts = ["--epochs", "1", "--seeds", "1", "--topk", "1"]
    opts += ["--candidates", "1"] if command == "gan" else ["--layers", "2"]
    argv = [command, "--data", str(make(tmp_path / "d.npz")), "--out", str(tmp_path / "o"), *opts]
    assert cli.main(argv) == 0

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(mod.shutil, "copy", full)
    with pytest.raises((SystemExit, OSError)):
        cli.main(argv)
    monkeypatch.undo()
    assert (tmp_path / "o" / "leaderboard.json").exists()


def test_08_a_npy_cube_is_read_whatever_the_training_array_was_called(tmp_path, monkeypatch):
    """Was: a super-resolution package trained with --cube-key a refused `predict.py --data lr.npy`
    ("array 'a' not found (has ['array'])"), the command of the user guide."""
    from dlnet import hsi_sr_data

    monkeypatch.setitem(sys.modules, "hsi_sr_data", hsi_sr_data)  # as inside a package
    cube = np.random.default_rng(0).random((32, 32, 4)).astype("float32")
    meta = {"preprocess": hsi_sr_data.build(cube[None], scale=2, patch=8)["preprocess"]}
    np.save(tmp_path / "lr.npy", cube[::2, ::2])
    try:
        X = inference.prepare_input(meta, {"data": {"cube_key": "a"}}, str(tmp_path / "lr.npy"))
    except SystemExit as e:
        pytest.fail(f"refused: {e}")
    assert len(X) > 0


def test_09_gan_with_images_that_are_not_square(tmp_path):
    """Was: `dlnet gan` ended with a RuntimeError traceback of torch.cat in mmd2."""
    data = _gan_npz(tmp_path / "d.npz", (40, 16, 8))
    argv = ["gan", "--data", str(data), "--out", str(tmp_path / "o"), "--epochs", "1", "--seeds", "1",
            "--candidates", "1"]  # fmt: skip
    try:
        cli.main(argv)  # trained, or refused in one line (SystemExit)
    except SystemExit:
        pass
    except RuntimeError as e:
        pytest.fail(f"traceback: {e}")


def test_10_gan_and_unfold_packages_run_from_any_folder(tmp_path):
    """Was: train.py and sample.py opened config.yaml of the current folder, and the tests of a GAN
    package did not find `model` (BUG-027 fixed the other packages)."""
    g, u = _gan_npz(tmp_path / "g.npz"), _unfold_npz(tmp_path / "u.npz")
    one = ["--epochs", "1", "--seeds", "1", "--topk", "1"]
    assert cli.main(["gan", "--data", str(g), "--out", str(tmp_path / "g"), "--candidates", "1", *one]) == 0  # fmt: skip
    assert cli.main(["unfold", "--data", str(u), "--out", str(tmp_path / "u"), "--layers", "2", *one]) == 0  # fmt: skip
    gan, unf = next((tmp_path / "g").glob("top1_*")), next((tmp_path / "u").glob("top1_*"))
    away = tmp_path / "elsewhere"
    away.mkdir()
    rc = {
        "gan tests": _run("-m", "pytest", "-q", "-p", "no:cacheprovider", gan / "tests", cwd=away),
        "gan train": _run(gan / "train.py", "--data", g, "--epochs", "1", cwd=away),
        "gan sample": _run(gan / "sample.py", cwd=away),
        "unfold train": _run(unf / "train.py", "--data", u, "--epochs", "1", cwd=away),
    }
    assert {k: r.returncode for k, r in rc.items()} == dict.fromkeys(rc, 0)


def test_11_unfold_declares_no_win_from_one_seed(tmp_path):
    """Was: with --seeds 1 the std is 0, so any margin was a win (`beats_iterative: true`)."""
    argv = ["unfold", "--data", str(_unfold_npz(tmp_path / "u.npz")), "--out", str(tmp_path / "o"),
            "--layers", "2", "--epochs", "5", "--seeds", "1"]  # fmt: skip
    assert cli.main(argv) == 0
    row = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"][0]
    assert row["n_seeds"] == 1 and row["beats_iterative"] is False


def test_13_bad_option_values_are_one_line(tmp_path):
    """Was: tracebacks for --target-cost abc, --extra-specs with broken JSON or no list, and --out
    that is a file; the first three after the reference and proxy stages."""
    _csv(tmp_path / "t.csv")
    (tmp_path / "bad.json").write_text('[{"op": "seq"')
    (tmp_path / "dict.json").write_text('{"op": "seq", "body": []}')
    (tmp_path / "file").write_text("x")
    cases = {
        "target-cost": ["--objective", "balanced", "--target-cost", "abc"],
        "broken json": ["--extra-specs", str(tmp_path / "bad.json")],
        "no list": ["--extra-specs", str(tmp_path / "dict.json")],
        "out is a file": ["--out", str(tmp_path / "file")],
    }
    raw = {}
    for name, extra in cases.items():
        argv = ["design", "--data", str(tmp_path / "t.csv"), "--target", "y", "--out",
                str(tmp_path / name), "--budget", "4ep", "--no-proxies", *FAST, *extra]  # fmt: skip
        try:
            cli.main(argv)
        except SystemExit:
            continue
        except Exception as e:  # noqa: BLE001 - what the user sees as a traceback
            raw[name] = type(e).__name__
    assert raw == {}


def test_12_forecasting_does_not_count_one_split_twice(tmp_path):
    """Was: --cv-splits 2 on a series made the same time-ordered split twice, called it "2 different
    splits" and refused the verdict because "some test rows were used" (none were)."""
    from dlnet import design_run

    np.savez(tmp_path / "s.npz", series=np.sin(np.arange(600) / 7).astype("float32"))
    args = argparse.Namespace(
        data=str(tmp_path / "s.npz"), seed=0, x_key=None, lookback=16, horizon=4
    )
    plugin = plugins.get_plugin("forecasting")
    folds, optimistic = design_run._build_folds(plugin, args, plugin.prepare(args), 2)
    same = len(folds) > 1 and torch.equal(folds[0]["Xva"], folds[1]["Xva"])
    assert (same, optimistic) == (False, False)


def test_14_the_trial_report_judges_a_regression_gap_by_its_unit():
    """Was: RMSE 233.7 against 234.1 "differ by more than 0.05: the split is small or the model is
    tuned to the validation split"."""
    from dlnet import report

    t = {"status": "succeeded", "hparams": {"epochs": 2},
         "final": {"val": {"rmse": 233.7, "score": -233.7}, "test": {"rmse": 234.1, "score": -234.1}}}  # fmt: skip
    rows = [{"epoch": 1, "train_loss": 1.0, "val": -240.0}, {"epoch": 2, "train_loss": 0.5, "val": -233.7}]  # fmt: skip
    assert not [o for o in report.observations(t, rows, None) if "tuned to the validation" in o]


def test_15_the_profile_knows_the_noise_formula_of_every_metric():
    """Was: profile.json said "no noise formula for the metric 'auroc'" while the leaderboard of the
    same run uses one (search.sampling_noise, since BUG-109)."""
    from dlnet import problem_spec

    assert all(search.sampling_noise(0.9, m, 40) > 0 for m in ("auroc", "f1_macro"))
    got = {m: problem_spec._noise(m, 40)["val_sampling_noise"] for m in ("auroc", "f1_macro")}
    assert None not in got.values(), got


def test_16_predict_steps_of_a_diffusion_package_are_checked(monkeypatch):
    """Was: predict.py --steps 0 sampled with the designed number without a word; -1 and 5000 ended
    in a traceback."""
    from dlnet import diffusion

    monkeypatch.setitem(sys.modules, "diffusion", diffusion)
    for steps in (0, -1, 5000):
        with pytest.raises((SystemExit, ValueError)):
            inference.diffusion_steps({"diffusion": {"steps": 5}}, steps)
