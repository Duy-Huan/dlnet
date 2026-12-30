"""The plugin `image_restoration` and the places it shows up: options, routing, candidates, the exported
package, the notebook and the MCP tools. Data, metrics and references: tests/test_restoration.py."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from dlnet import cli, explore, export, inference, plugins, restoration_data, samples
from dlnet.cli_util import CliError
from dlnet.plugins import image_restoration as P
from dlnet.zoo import families


def photos(n=10, side=32, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:side, 0:side] / side
    turn = rng.uniform(0, 6.28, (n, 1, 1, channels))
    X = 128 + 90 * np.sin(9 * xx[None, ..., None] + 4 * yy[None, ..., None] + turn)
    return X.round().astype(np.uint8)


def args_of(path, *more):
    return cli.build_parser().parse_args(["design", "--data", str(path), *more])


def prepare(path, *more):
    a = args_of(path, "--plugin", "image_restoration", "--sr-patch", "16", *more)
    return plugins.get_plugin("image_restoration").prepare(a)


@pytest.fixture
def clean(tmp_path):
    np.savez(tmp_path / "photos.npz", X=photos())
    return tmp_path / "photos.npz"


@pytest.fixture
def pairs(tmp_path):
    good = photos()
    bad = np.clip(good + np.random.default_rng(1).normal(scale=20, size=good.shape), 0, 255).astype(
        np.uint8
    )
    np.savez(tmp_path / "pairs.npz", noisy=bad, clean=good)
    return tmp_path / "pairs.npz"


# ------------------------------------------------------------------------------- options


def test_the_task_is_never_guessed(clean, capsys):
    with pytest.raises(CliError, match="needs --task: denoising") as e:
        prepare(clean)
    assert e.value.error_id == "E-OPTION-VALUE" and "--noise-sigma 25" in str(e.value)


def test_tasks_and_their_defaults(clean):
    d = prepare(clean, "--task", "denoising")
    assert d["scale"] == 1 and d["preprocess"]["noise"] == {"kind": "white", "std": 25 / 255}
    d = prepare(clean, "--task", "deblurring", "--degrade", "motion", "--blur-length", "5")
    assert d["info"]["blur"]["length"] == 5 and d["preprocess"]["noise"] is None
    d = prepare(clean, "--task", "super_resolution")
    assert d["scale"] == 2 and d["info"]["degradation"] == "bicubic" and d["Xte"].shape[-1] == 16
    with pytest.raises(CliError, match="--degrade gauss") as e:
        prepare(clean, "--task", "deblurring")
    assert e.value.error_id == "E-OPTION-VALUE"  # the hint is about the option, not about the data
    with pytest.raises(CliError, match="--scale 3 is for --task super_resolution"):
        prepare(clean, "--task", "denoising", "--scale", "3")


def test_data_that_cannot_be_used_is_a_data_error(tmp_path):
    X = photos().astype(np.float32)
    X[0, 0, 0, 0] = np.nan
    np.savez(tmp_path / "nan.npz", X=X)
    with pytest.raises(CliError, match="NaN") as e:
        prepare(tmp_path / "nan.npz", "--task", "denoising")
    assert e.value.error_id == "E-DATA-UNUSABLE"


def test_real_pairs_need_no_task(pairs):
    d = prepare(pairs)
    assert d["info"]["pairs"] and d["preprocess"]["noise"] is None
    assert any("real pairs" in line for line in d["protocol"])
    assert prepare(pairs, "--task", "denoising")["info"]["task"] == "denoising"


@pytest.mark.parametrize("task, plugin, extra", [("denoising", "image_reconstruction", []),
                                                 ("deblurring", "hsi_sr", ["--cube-key", "X"])])  # fmt: skip
def test_the_task_with_another_plugin_says_which_one(clean, task, plugin, extra):
    a = args_of(clean, "--plugin", plugin, "--task", task, *extra)
    with pytest.raises(CliError, match="add --plugin image_restoration"):
        plugins.get_plugin(plugin).prepare(a)


def test_names_for_the_plugin():
    for alias in ("restoration", "denoising", "deblurring", "image_restoration"):
        assert plugins.get_plugin(alias).name == "image_restoration"


# ------------------------------------------------------------------------------- routing


def test_detects_real_pairs_only(tmp_path, pairs, clean):
    p = plugins.get_plugin("image_restoration")
    assert p.detect(str(pairs)) == 0.97 and p.detect(str(clean)) == 0.0
    assert p.detect("photos.csv") == 0.0
    (tmp_path / "broken.npz").write_bytes(b"no zip")
    assert p.detect(str(tmp_path / "broken.npz")) == 0.0
    np.savez(tmp_path / "other.npz", input=np.zeros((9, 4)), target=np.zeros((9, 4)))
    assert p.detect(str(tmp_path / "other.npz")) == 0.0  # a table, not images
    np.savez(tmp_path / "sizes.npz", noisy=np.zeros((9, 8, 8)), clean=np.zeros((9, 4, 4)))
    assert p.detect(str(tmp_path / "sizes.npz")) == 0.0


def test_header_of_a_long_dtype_is_read(tmp_path):
    """The .npy format 2.0, which numpy writes for long headers."""
    a = np.zeros((6, 8, 8), np.float32)
    import zipfile

    with zipfile.ZipFile(tmp_path / "v2.npz", "w") as z:
        for name in ("noisy", "clean"):
            b = io.BytesIO()
            np.lib.format.write_array(b, a, version=(2, 0))
            z.writestr(f"{name}.npy", b.getvalue())
    assert plugins.get_plugin("image_restoration").detect(str(tmp_path / "v2.npz")) == 0.97


# ------------------------------------------------------------------------------- warnings


def test_copies_are_found_below_the_noise(tmp_path):
    X = photos(8)
    np.savez(tmp_path / "x.npz", X=np.concatenate([X, X]), who=np.tile(np.arange(8), 2))
    d = prepare(tmp_path / "x.npz", "--task", "denoising")
    assert any("exact copies of training images" in w for w in d["warnings"])
    d = prepare(tmp_path / "x.npz", "--task", "denoising", "--group-key", "who")
    assert not any("copies" in w for w in d["warnings"])  # the groups keep them together


def test_few_images_and_invalid_values_are_said(tmp_path):
    rng = np.random.default_rng(0)
    cube = rng.random((96, 64, 6)).astype(np.float32)
    cube[40, 30, 2] = 1e9
    np.save(tmp_path / "c.npy", cube)
    d = prepare(tmp_path / "c.npy", "--task", "denoising")
    text = " ".join(d["warnings"])
    assert "Fewer than 5 images" in text and "cubes" not in text and "left out" in text


def test_a_cube_that_looks_like_grey_images_is_pointed_out(tmp_path):
    np.savez(tmp_path / "g.npz", X=photos(90, 16, 1)[..., 0])
    d = prepare(tmp_path / "g.npz", "--task", "denoising")
    assert any("--cube-key" in w and "90 grey images" in w for w in d["warnings"])


# ------------------------------------------------------------------------------- candidates


def test_candidates_of_images_and_of_cubes(clean, tmp_path):
    p = plugins.get_plugin("image_restoration")
    prof = p.profile(prepare(clean, "--task", "denoising"))
    assert "SAM" not in prof["primary_metric"] and prof["task"] == "denoising"
    cands = p.generate(prof, 1, 0)
    assert {c["family"] for c in cands} <= set(families.RESTORATION) and len(cands) >= 4
    np.savez(tmp_path / "c.npz", X=np.random.default_rng(0).random((8, 32, 32, 9)))
    prof = p.profile(prepare(tmp_path / "c.npz", "--task", "denoising"))
    assert "SAM" in prof["primary_metric"]
    assert {c["family"] for c in p.generate(prof, 1, 0)} >= {"mst", "lowrank"}
    prof["max_params"] = 1  # nothing fits, and the same config is not tried twice
    assert p.generate(prof, 9, 0) == []
    assert set(explore.families_of("image_restoration")) == set(families.RESTORATION_CUBE)


def test_a_noisy_cube_gets_a_network_that_gives_the_image_itself(tmp_path):
    """The correction of 16 channels has rank 16: it cannot take away the white noise of 20 bands."""
    p = plugins.get_plugin("image_restoration")
    np.savez(tmp_path / "c.npz", X=np.random.default_rng(0).random((8, 32, 32, 20)))
    noisy = prepare(tmp_path / "c.npz", "--task", "denoising")
    cands = p.generate(p.profile(noisy), 1, 0)
    assert cands and {c["head"] for c in cands} == {"dense"} and p.zoo_input(noisy)[2] == "dense"
    assert all(P.any_size(c) for c in cands)
    net = p.build_model(cands[0], 20, 20).eval()
    assert net(torch.rand(1, 20, 37, 30)).shape == (1, 20, 37, 30)
    blurred = prepare(tmp_path / "c.npz", "--task", "deblurring", "--degrade", "gauss")
    assert p.profile(blurred)["head"] == "sr1"  # no noise: the correction is as simple as the scene
    assert p.zoo_input(prepare(tmp_path / "c.npz", "--task", "super_resolution"))[2] == "sr2"


def _cfg(spec):
    return {
        "spec": spec,
        "input": {"kind": "map", "dims": [3, 16, 16]},
        "head": "sr1",
        "out_dim": 3,
    }


def test_networks_bound_to_one_size_are_left_out(clean):
    fine = _cfg({"op": "seq", "body": [{"op": "conv", "out": 8, "k": 3, "s": 1}]})
    p = plugins.get_plugin("image_restoration")
    before = torch.get_rng_state()
    assert P.any_size(fine)
    assert torch.equal(torch.get_rng_state(), before)  # the seed of the search does not move
    assert p.build_model(fine, 3, 3)(torch.rand(1, 3, 20, 20)).shape == (1, 3, 20, 20)
    d = prepare(clean, "--task", "denoising")
    kept = p.generate_zoo(d, p.profile(d), 6, 0)
    assert len(kept) == 6 and all(P.any_size(c) and c["scale"] == 1 for c in kept)
    assert p.generate_zoo(d, {"max_params": 1}, 3, 0) == []  # every block tried, none small enough


def test_the_package_gets_the_settings_of_the_data(clean):
    p = plugins.get_plugin("image_restoration")
    d = prepare(clean, "--task", "denoising")
    c = json.loads(json.dumps(p.data_config(d)))
    again = restoration_data.from_config(clean, c, c, seed=0)
    assert again["protocol"] == d["protocol"] == c["conditions"] and torch.equal(
        again["Xte"], d["Xte"]
    )
    assert {r["name"] for r in p.reference(d)} >= {"degraded_input", "non_local_means"}


def test_a_mutated_network_of_one_size_is_refused(monkeypatch):
    class OneSize(torch.nn.Module):
        def forward(self, x):
            return x + torch.zeros(16, 16)

    class Shrinks(torch.nn.Module):
        def forward(self, x):
            return x[..., :16, :16]

    for k, net in enumerate((OneSize, Shrinks)):
        monkeypatch.setattr(P.zoo, "build_model", lambda *a, net=net: net())
        with pytest.raises(ValueError, match="size of the training patches"):
            plugins.get_plugin("image_restoration").build_model(_cfg({"op": f"fake{k}"}), 3, 3)


def test_saved_runs_belong_to_one_noise(clean):
    """search.RunCache reads the lazy training inputs: another noise is another run."""
    from dlnet import search

    def key(level):
        h = hashlib.sha256()
        search._digest(h, prepare(clean, "--task", "denoising", "--noise-sigma", level)["Xtr"])
        return h.hexdigest()

    assert key("25") == key("25") != key("26")


# ------------------------------------------------------------------------------- surfaces


def test_metrics_in_words():
    m = {"psnr": 30.123, "ssim": 0.91234, "rmse": 0.03, "score": 30.123}
    for f in (export._fmt, export._short):
        assert f(m, "restoration").startswith("PSNR 30.12 dB (SSIM 0.9123")


def test_sample_file_routes_to_the_plugin(tmp_path):
    s = samples.make("image_restoration", tmp_path / "s")
    assert plugins.get_plugin("image_restoration").detect(str(s.path)) == 0.97
    assert prepare(s.path)["info"]["pairs"]


def test_mcp_options_reach_the_command_line(tmp_path):
    from dlnet import mcp_schema

    props = mcp_schema.DATA_ARGS
    assert set(restoration_data.TASKS) <= set(props["task"]["enum"])
    assert {"noise", "noise_sigma", "blur_length"} <= set(mcp_schema.SR_OPTIONS) & set(props)
    assert props["noise"]["enum"] == list(restoration_data.D.NOISE_KINDS)


def test_prepare_input_reports_files_it_cannot_use(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "restoration_data", restoration_data
    )  # as next to it in a package
    meta = {"preprocess": {"type": "restoration", "bands": 3, "lo": 0.0, "hi": 255.0, "scale": 1}}
    np.savez(tmp_path / "x.npz", other=np.zeros(3))
    with pytest.raises(SystemExit, match="noisy"):
        inference.prepare_input(meta, {"data": {}}, str(tmp_path / "x.npz"))
    np.save(tmp_path / "x.npy", photos(1))
    assert len(inference.prepare_input(meta, {"data": {}}, str(tmp_path / "x.npy"))) == 1


# ------------------------------------------------------------------------------- the package


@pytest.mark.e2e
@pytest.mark.parametrize("case", ["denoising", "deblurring", "super_resolution", "pairs", "cube"])
def test_package_repeats_the_data_and_restores_other_sizes(tmp_path, case, clean, pairs):
    """Search, train.py and predict.py work on the same images and the same noise; the package needs no
    DLNet (it runs where `dlnet` cannot be imported)."""
    data, more = clean, ["--task", case]
    if case == "deblurring":
        more += ["--degrade", "gauss", "--noise-sigma", "2"]
    if case == "pairs":
        data, more = pairs, []
    if case == "cube":
        cubes = np.random.default_rng(0).random((6, 32, 32, 6)).astype(np.float32)
        np.savez(tmp_path / "cubes.npz", X=cubes)
        data, more = tmp_path / "cubes.npz", ["--task", "denoising", "--noise", "mixture"]
    out = tmp_path / "out"
    argv = ["design", "--data", str(data), "--plugin", "image_restoration", *more, "--sr-patch", "16", "--budget", "25",
            "--topk", "1", "--per-family", "1", "--zoo", "0", "--evolve", "0", "--no-proxies", "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    d = prepare(data, *more)
    board = (out / "leaderboard.md").read_text()
    assert all(line in board for line in d["protocol"])
    assert "degraded_input" in board or case == "super_resolution"
    pkg = next(out.glob("top1_*"))
    report = (pkg / "report.md").read_text()
    assert "PSNR" in report and "restores new images" in report and "label units" not in report
    assert all(f"- {line}" in report for line in d["protocol"])
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "dlnet.py").write_text("raise ImportError('a package must not need DLNet')")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(blocked)}

    def run(*a):
        r = subprocess.run(
            [sys.executable, *a], cwd=pkg, capture_output=True, text=True, check=False, env=env
        )
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-1500:]
        return r.stdout

    run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    # the package makes exactly the arrays of the search
    np.savez(
        tmp_path / "want.npz",
        **{f"{k}{p}": np.asarray(d[k + p]) for k in "Xy" for p in ("tr", "va", "te")},
    )
    run("-c", "import json, numpy as np, restoration_data as R; c = json.load(open('config.yaml')); "
        f"d = R.from_config({str(data)!r}, c['data'], c['data'], seed=c['split_seed']); w = np.load({str(tmp_path / 'want.npz')!r}); "
        "assert all(np.array_equal(np.asarray(d[k]), w[k]) for k in w.files)")  # fmt: skip
    text = run("train.py", "--data", str(data), "--epochs", "1")
    assert "PSNR" in text and ("without a network" in text) == (d["scale"] == 1)
    # an image of another size, with its truth
    s, c = d["scale"], d["in_dim"]
    big = np.random.default_rng(3).random((41 * s, 30 * s, c)).astype(np.float32) * (
        1 if case == "cube" else 255
    )
    np.save(tmp_path / "small.npy", big[::s, ::s])
    np.save(tmp_path / "truth.npy", big)
    text = run("predict.py", "--data", str(tmp_path / "small.npy"), "--truth", str(tmp_path / "truth.npy"),
               "--out", str(tmp_path / "r"), "--export", str(tmp_path / "m.pt2"))  # fmt: skip
    assert np.load(tmp_path / "r.npy").shape == (1, 41 * s, 30 * s, c)
    assert (
        "restored: PSNR" in text
        and ("input:" in text) == (s == 1)
        and (tmp_path / "m.pt2").exists()
    )
    # the notebook uses the same module
    nb = json.loads((out / "baselines.ipynb").read_text())
    assert "restoration_data.from_config" in "".join("".join(x["source"]) for x in nb["cells"])
