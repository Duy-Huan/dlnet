"""The options and conditions of the super-resolution protocol outside the plugin: MCP tools, replay of a
design, the notebook, the leaderboard and the exported package."""

import types

import mcp_fixtures
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from test_hsi_sr_protocol import _file, _same, args, scene

from dlnet import hsi_sr_data as D
from dlnet import plugins

svc = mcp_fixtures.svc


def test_the_mcp_tools_pass_every_option_and_check_the_files(svc):
    from dlnet.mcp_schema import DATA_ARGS, SR_OPTIONS, SR_SENSORS
    from dlnet.service import ServiceError

    assert set(SR_SENSORS) == set(D.SENSORS)
    assert set(DATA_ARGS["degrade"]["enum"]) == set(D.DEGRADATIONS)
    assert set(DATA_ARGS["sr_split"]["enum"]) == set(D.SPLITS)
    assert set(SR_OPTIONS) <= set(DATA_ARGS)
    folder = svc.ws.root / "data"
    folder.mkdir(exist_ok=True)
    np.savez(folder / "s.npz", hr=scene())
    np.save(folder / "w.npy", np.linspace(450, 800, 6))
    np.save(folder / "r.npy", np.ones((2, 6), np.float32))
    a = {"data": "data/s.npz", "plugin": "hsi_sr", "sr_patch": 16, "task": "fusion", "msi_response": "ikonos4",
         "wavelengths": "data/w.npy", "noise_snr": -3.0, "region_place": 1, "keep_invalid": True}  # fmt: skip
    prof = svc.call("dlnet_profile", a)["profile"]
    assert (
        prof["msi_bands"] == 4
        and prof["regions"]["test"] == [80, 0, 16, 64]
        and prof["noise"]["lr_snr"] == -3.0
    )
    argv = svc._design_argv(a, "design", svc.ws.root / "out")
    assert {
        "--msi-response=ikonos4",
        "--noise-snr=-3.0",
        "--region-place=1",
        "--keep-invalid",
    } <= set(argv)
    assert f"--wavelengths={folder / 'w.npy'}" in argv
    argv = svc._design_argv(
        {**a, "msi_response": "data/r.npy", "keep_invalid": False}, "design", svc.ws.root / "out"
    )
    assert f"--msi-response={folder / 'r.npy'}" in argv and "--keep-invalid" not in argv
    for k in ("wavelengths", "msi_response"):
        with pytest.raises(ServiceError, match="outside the workspace"):
            svc._design_argv({**a, k: "../../secret.npy"}, "design", svc.ws.root / "out")


def test_a_replay_names_the_wavelength_file_and_a_sensor_is_not_a_file():
    from dlnet import design_run, pack

    a = types.SimpleNamespace(
        data="/home/me/s.npz", msi_response="ikonos4", wavelengths="/home/me/w.txt"
    )
    values = design_run.replay_of(a)
    assert values == {"data": "s.npz", "msi_response": "ikonos4", "wavelengths": "w.txt"}
    board = {"top_k": [], "budget": {"mode": "work", "budget": "8ep"}}
    why = lambda **v: " ".join(pack._replay(board, v)["reasons"])
    assert "a wavelength file was used" in why(**values) and "response file" not in why(**values)
    assert "a response file was used" in why(msi_response="r.npy")


def test_the_notebook_builds_the_data_of_the_config_and_of_an_old_package(tmp_path, capsys):
    from dlnet.notebook import baselines

    f = _file(tmp_path)
    p = plugins.get_plugin("hsi_sr")
    d = p.prepare(args(f, degrade="airy", noise_snr=30.0, region_place=2))
    code = next(v for v in _cells(baselines) if "hsi_sr_data" in v).format(
        data=str(f), cube_key=None
    )
    run = lambda dc, module: _run_cell(code, dc, module)
    _same(run(p.data_config(d), D), d)
    old = types.SimpleNamespace(
        build=lambda *a, **k: D.build(*a, **k), load=D.load
    )  # no from_config
    dc = {"scale": 2, "patch": 16, "degradation": "bicubic", "cube_key": None}
    _same(run(dc, old), D.build(scene()[None], 2, 16, 0))
    _same(run(dc, D), run(dc, old))
    assert "Split: tiles" in capsys.readouterr().out


def _cells(module):
    for v in vars(module).values():
        if isinstance(v, dict) and isinstance(v.get("hsi_sr"), str):
            yield v["hsi_sr"]


def _run_cell(code, dc, module):
    pkg = types.SimpleNamespace(cfg={"data": dc, "split_seed": 0}, hsi_sr_data=module)
    env = {"use": lambda name: pkg, "BASELINES": ["top1"]}
    exec(code, env)  # noqa: S102 - the cell of the generated notebook
    return env["data"]


@pytest.mark.e2e
def test_a_design_with_a_protocol_exports_a_package_that_repeats_it(tmp_path):
    """The CLI with regions, a kernel and noise: the leaderboard states them, train.py repeats them."""
    import json
    import subprocess
    import sys

    from dlnet import cli

    f, out = _file(tmp_path), tmp_path / "out"
    assert cli.main(["design", "--data", str(f), "--budget", "8ep", "--topk", "1", "--sr-patch", "16", "--per-family", "1",
                     "--zoo", "0", "--evolve", "0", "--degrade", "moffat", "--noise-snr", "30", "--region-place", "1",
                     "--out", str(out)]) == 0  # fmt: skip
    md = (out / "leaderboard.md").read_text()
    assert (
        "**Data protocol**" in md and "test 80,0,16,64" in md and "moffat" in md and "30 dB" in md
    )
    assert "moffat" in " ".join(json.loads((out / "profile.json").read_text())["protocol"])
    pkg = next(out.glob("top1_*"))
    r = subprocess.run([sys.executable, "train.py", "--data", str(f), "--epochs", "1"], cwd=pkg, capture_output=True,
                       text=True, check=False)  # fmt: skip
    assert r.returncode == 0 and "test 80,0,16,64" in r.stdout and "30 dB" in r.stdout, r.stderr[
        -800:
    ]
    pre = json.loads((pkg / "preprocess.json").read_text())["preprocess"]
    assert pre["degradation"] == "moffat" and pre["blur"]["size"] == 8
