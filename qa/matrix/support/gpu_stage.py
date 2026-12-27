"""The GPU stage of `qa/release_qa.py`, run with `dlnet run-script` inside a scratch HOME in which the
owner's GPU environment (`~/.dlnet/gpu`) is linked read-only.

    gpu_stage.py design   a design on a hyperspectral cube on the device
    gpu_stage.py resume   a trial killed with SIGKILL after 2 epochs and resumed on the device
    gpu_stage.py study    a 2-variant study on the device
    gpu_stage.py pack     a pack made on the device, verified without a GPU

`QA_DEVICE` (default `cuda`) names the device. With `cuda` the script first asks the product
(`dlnet env status --json`; the torch of `run-script` is the bundled CPU one and says nothing). With
no GPU card at all (`nvidia-smi` lists none) it prints `ROW SKIP` and the stage says SKIPPED; with a
card that the product does not use it FAILS, because a silent skip would hide that fault.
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
WS = Path(os.environ.get("DLNET_WORKSPACE", "."))


def product_device(run=None) -> tuple[bool, str]:
    """`(ready, device name)` as the INSTALLED PRODUCT says it (`dlnet env status --json`). The torch
    of `dlnet run-script` is the bundled CPU one and says nothing about the owner's GPU environment."""
    run = run or lib.sh
    rc, text = run([lib.DLNET, "env", "status", "--json"], timeout=300)
    if rc != 0:
        return False, ""
    start = text.find("{")
    try:
        doc = json.loads(text[start:]) if start >= 0 else {}
    except ValueError:
        return False, ""
    probe = doc.get("torch") or {}
    devices = probe.get("devices") or []
    ok = bool(doc.get("ready")) and bool(probe.get("available")) and bool(devices)
    return ok, devices[0] if ok else ""


def card_name(run=None) -> str:
    """The first GPU card the machine shows (`nvidia-smi`), "" when there is none."""
    run = run or lib.sh
    rc, text = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=60)
    lines = [x.strip() for x in text.splitlines() if x.strip()] if rc == 0 else []
    return lines[0] if lines else ""


def judge(device: tuple[bool, str], card: str | None = None) -> tuple[str, str]:
    """`('run'|'skip'|'fail', why)`. A card the product does not use is a FAIL: a silent skip would
    hide exactly the fault this stage exists for."""
    ready, name = device
    if ready:
        return "run", name
    card = card_name() if card is None else card
    if not card:
        return "skip", "no GPU card is visible here (nvidia-smi lists none)"
    return (
        "fail",
        (
            f"nvidia-smi shows {card}, but `dlnet env status` reports no device: the GPU environment "
            "is missing, broken or not used by the product"
        ),
    )


def board_device(board: dict) -> tuple[str, str]:
    """`(device, gpu name)` from the `env` block of the leaderboard (`env_info`); products from
    before that block only have the requested `budget.device`."""
    budget = board.get("budget") or {}
    env = board.get("env") or budget.get("env")
    if isinstance(env, dict):
        return str(env.get("device") or ""), str(env.get("gpu") or "")
    return str(budget.get("device") or ""), ""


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
        try:
            device, gpu = board_device(json.loads(board.read_text()))
        except (OSError, ValueError):
            device, gpu = "", ""
        R.check(
            "the leaderboard says the run used the GPU",
            device == "cuda",
            f"env.device={device!r} gpu={gpu!r}",
        )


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


def pack() -> None:
    """A pack made on the device must verify in a container that has no GPU (the old rule failed on
    correct data there). The second run has an empty HOME (no `~/.dlnet/gpu`), no visible device."""
    import research_pack

    w = WS / "gpu-pack"
    zp = research_pack.prepare(R, w, DEVICE)
    if zp is None:
        return
    home = WS / "cpu-only-home"
    home.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HOME": str(home), "CUDA_VISIBLE_DEVICES": "", "DLNET_WORKSPACE": str(w)}
    rc, text = lib.sh(
        [lib.DLNET, "pack", "verify", str(zp), "--data", "data/t.csv"],
        env=env,
        cwd=str(w),
        timeout=1800,
    )
    R.check("a pack made on the GPU verifies without a GPU", rc == 0, text[-500:])
    R.check(
        "the rule is named exact, close or mean",
        any(word in text.lower() for word in ("exact", "close", "mean"))
        and "spread" not in text.lower(),
        text[-300:],
    )


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("design", "resume", "study", "pack"):
        print("usage: gpu_stage.py design|resume|study|pack")
        return 2
    if DEVICE != "cpu":
        kind, why = judge(product_device())
        if kind == "skip":
            print(f"ROW SKIP {why}")
            print("GPU DONE ok=0 bad=0 skipped")
            return 0
        if kind == "fail":
            R.check("the product sees the GPU the machine has", False, why)
            return R.done()
    {"design": design, "resume": resume, "study": study, "pack": pack}[mode]()
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
