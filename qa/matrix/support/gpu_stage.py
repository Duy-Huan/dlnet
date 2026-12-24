"""The GPU stage of `qa/release_qa.py`, run with `dlnet run-script` inside a scratch HOME in which the
owner's GPU environment (`~/.dlnet/gpu`) is linked read-only.

    gpu_stage.py design   a design on a hyperspectral cube on the device
    gpu_stage.py resume   a trial killed with SIGKILL after 2 epochs and resumed on the device
    gpu_stage.py study    a 2-variant study on the device

`QA_DEVICE` (default `cuda`) names the device. With `cuda` the script first checks that torch sees a
GPU and prints `ROW SKIP no CUDA device` when it does not (the stage then says SKIPPED, never PASS).
`QA_DEVICE=cpu` is only for testing the script itself. Output markers as in lib.py.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("SUPPORT", str(Path(__file__).parent)))
import lib

DEVICE = os.environ.get("QA_DEVICE", "cuda")
R = lib.Report("GPU")
WS = Path(os.environ["DLNET_WORKSPACE"])


def have_device() -> bool:
    """True when this process (the installed product's Python, with the owner's GPU environment
    first on its path) sees the device."""
    if DEVICE == "cpu":
        return True
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - no torch or a broken driver: no device
        return False


def design() -> None:
    data = lib.make_data("hsi", str(WS / "data"))
    out = str(WS / "runs" / "gpu-design")
    argv = lib.design_argv(data, out, budget=os.environ.get("QA_BUDGET", "60s")) + [
        "--device",
        DEVICE,
    ]
    rc, text = lib.sh(argv, timeout=900)
    R.check("design on the device finishes", rc == 0 and "Traceback" not in text, text[-600:])
    board = Path(out) / "leaderboard.json"
    R.check("a leaderboard was written", board.is_file())
    R.check(
        "a Top-1 package exists",
        any(Path(out).glob("*/model.py")) or any(Path(out).glob("**/model.py")),
    )
    if DEVICE != "cpu":
        blob = text + (board.read_text() if board.is_file() else "")
        R.check("the run says it used the GPU", "cuda" in blob.lower(), blob[-300:])


def resume() -> None:
    data = lib.make_data("tab-binary", str(WS / "data"))
    out = str(WS / "runs" / "gpu-resume")
    rc, text = lib.sh(lib.design_argv(data, out, budget="15s") + ["--device", DEVICE], timeout=400)
    pkgs = sorted(Path(out).glob("**/model.py"))
    R.check("a design to train", rc == 0 and bool(pkgs), text[-400:])
    if not pkgs:
        return
    pkg, epochs = pkgs[0].parent, 12
    argv = [
        lib.DLNET,
        "trials",
        "train",
        "--workspace",
        str(WS),
        "--package",
        str(pkg),
        "--data",
        data["path"],
        "--target",
        "y",
        "--epochs",
        str(epochs),
        "--seed",
        "3",
        "--device",
        DEVICE,
        "--json",
    ]
    proc = subprocess.Popen(
        argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    tdir = None
    end = time.time() + 300
    while time.time() < end and proc.poll() is None:
        found = sorted((WS / "trials").glob("*/metrics.jsonl")) if (WS / "trials").is_dir() else []
        if found and len(found[0].read_text().splitlines()) >= 2:
            tdir = found[0].parent
            break
        time.sleep(0.5)
    R.check("the trial trained 2 epochs before the kill", tdir is not None)
    if tdir is None:
        return
    before = tdir.joinpath("metrics.jsonl").read_text().splitlines()
    os.killpg(proc.pid, signal.SIGKILL)  # only the process group this script started, by PID
    proc.wait(timeout=30)
    R.check("a checkpoint survived the kill", (tdir / "last.pt").is_file())
    rc, text = lib.sh(
        [lib.DLNET, "trials", "resume", tdir.name, "--workspace", str(WS), "--json"], timeout=120
    )
    R.check("resume is accepted", rc == 0, text[-300:])
    end, status = time.time() + 600, ""
    while time.time() < end:
        f = tdir / "trial.json"
        status = json.loads(f.read_text()).get("status", "") if f.is_file() else ""
        if status in ("succeeded", "failed", "cancelled", "lost"):
            break
        time.sleep(1)
    R.check("the resumed trial succeeds", status == "succeeded", status)
    rows = [json.loads(x) for x in tdir.joinpath("metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("epoch") is not None]  # the last line is the final summary
    R.check(
        "the epochs before the kill are unchanged",
        tdir.joinpath("metrics.jsonl").read_text().splitlines()[: len(before)] == before,
    )
    R.check(
        f"all {epochs} epochs are recorded once",
        len({r.get("epoch") for r in rows}) == len(rows) == epochs,
    )


def study() -> None:
    data = lib.make_data("tab-binary", str(WS / "data"))
    out = str(WS / "runs" / "gpu-study")
    rc, text = lib.sh(lib.design_argv(data, out, budget="15s") + ["--device", DEVICE], timeout=400)
    R.check("a design to study", rc == 0, text[-300:])
    rc, text = lib.sh(
        [
            lib.DLNET,
            "study",
            "ablate",
            out,
            "--workspace",
            str(WS),
            "--data",
            data["path"],
            "--target",
            "y",
            "--epochs",
            "2",
            "--max-variants",
            "2",
            "--device",
            DEVICE,
            "--name",
            "qa-gpu",
            "--json",
        ],
        timeout=1200,
    )
    R.check("the study finishes on the device", rc == 0 and "Traceback" not in text, text[-600:])
    rc, text = lib.sh(
        [lib.DLNET, "study", "show", "qa-gpu", "--workspace", str(WS), "--json"], timeout=120
    )
    R.check("the study can be shown", rc == 0, text[-300:])


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("design", "resume", "study"):
        print("usage: gpu_stage.py design|resume|study")
        return 2
    if not have_device():
        print("ROW SKIP no CUDA device is visible to the installed product")
        print("GPU DONE ok=0 bad=0 skipped")
        return 0
    {"design": design, "resume": resume, "study": study}[mode]()
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
