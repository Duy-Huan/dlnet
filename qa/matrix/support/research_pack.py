"""J12 / J13: the research pack of the installed product, end to end, by what a researcher types.

    research_pack.py j12   design -> novelty -> benchmark of an own network in TWO files -> pack --zip -> pack verify
    research_pack.py j13   the same pack with one changed byte must FAIL `pack verify` and name the file

Real trainings on a small table (epoch budgets, seeded), a few minutes. A DLNet without these commands
is SKIPPED by the runner before this script starts (qa/matrix/run_matrix.py `detect_absent`).
"""

import os
import shutil
import sys
from pathlib import Path

import lib

D = lib.DLNET
BLOCKS = '''"""The blocks of my network (plain PyTorch)."""
from torch import nn


def body(in_dim, width, out_dim):
    return nn.Sequential(nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, out_dim))
'''
MYMODEL = """import blocks
from torch import nn


class Net(nn.Module):
    def __init__(self, in_dim, out_dim, width=16):
        super().__init__()
        self.body = blocks.body(in_dim, width, out_dim)

    def forward(self, x):
        return self.body(x)
"""
FAST = [
    "--zoo",
    "0",
    "--per-family",
    "1",
    "--evolve",
    "0",
    "--no-proxies",
    "--threads",
    "1",
]


def table(rows=200):
    import random

    rng = random.Random(0)
    lines = ["f0,f1,f2,f3,y"]
    for _ in range(rows):
        v = [rng.gauss(0, 1) for _ in range(4)]
        lines.append(",".join(f"{x:.5f}" for x in v) + f",{int(v[0] + v[1] > 0)}")
    return "\n".join(lines) + "\n"


def prepare(rep, w: Path, device: str = "cpu") -> Path | None:
    """Everything up to the zip; returns the zip (None when a step failed)."""
    (w / "data").mkdir(parents=True, exist_ok=True)
    (w / "data" / "t.csv").write_text(table())
    (w / "blocks.py").write_text(BLOCKS)
    (w / "mymodel.py").write_text(MYMODEL)
    env = {**os.environ, "DLNET_WORKSPACE": str(w)}

    def run(name, *argv, timeout=900):
        rc, out = lib.sh([D, *argv], env=env, cwd=str(w), timeout=timeout)
        return rep.check(name, rc == 0 and lib.TRACE not in out, f"rc={rc}: {out[-400:]}"), out

    ok, _ = run("design", "design", "--data", "data/t.csv", "--target", "y", "--budget", "16ep", "--topk", "2",
                "--out", "runs/r", *FAST, "--device", device)  # fmt: skip
    if not ok:
        return None
    ok, out = run("novelty names the nearest known designs", "novelty", "runs/r", "--rank", "1")
    rep.check("novelty answers in words", ok and "nearest" in out.lower(), out[-300:])
    ok, _ = run("benchmark check accepts the two files", "benchmark", "check", "--model", "mymodel.py:Net",
                "--against", "runs/r", "--data", "data/t.csv", "--target", "y")  # fmt: skip
    ok, _ = run("benchmark of the own network (two files) against the baselines", "benchmark", "--model", "mymodel.py:Net",
                "--against", "runs/r", "--data", "data/t.csv", "--target", "y", "--epochs", "2", "--seeds", "3",
                "--lr-grid", "0.003,0.001", "--device", device, "--amp", "off", "--jobs", "2", "--run-name", "bm1",
                timeout=1800)  # fmt: skip
    if not ok:
        return None
    ok, _ = run("pack --zip", "pack", "bm1", "--out", "packs/bm1", "--zip")
    zp = w / "packs" / "bm1.zip"
    rep.check("the zip exists", ok and zp.is_file(), str(zp))
    return zp if ok and zp.is_file() else None


def j12() -> int:
    rep = lib.Report("J12")
    w = Path(os.environ["SCRATCH"]) / "j12"
    zp = prepare(rep, w)
    if zp:
        env = {**os.environ, "DLNET_WORKSPACE": str(w)}
        rc, out = lib.sh(
            [D, "pack", "verify", str(zp), "--data", "data/t.csv"],
            env=env,
            cwd=str(w),
            timeout=1800,
        )
        rep.check("pack verify passes on the zip", rc == 0, out[-400:])
        rc, out = lib.sh(
            [D, "pack", "verify", "packs/bm1", "--quick", "--data", "data/t.csv"],
            env=env,
            cwd=str(w),
            timeout=900,
        )
        rep.check("pack verify --quick passes on the folder", rc == 0, out[-400:])
    return rep.done()


def j13() -> int:
    rep = lib.Report("J13")
    w = Path(os.environ["SCRATCH"]) / "j13"
    if prepare(rep, w) is None:
        return rep.done()
    env = {**os.environ, "DLNET_WORKSPACE": str(w)}
    forged = w / "packs" / "forged"
    shutil.copytree(w / "packs" / "bm1", forged)
    victim = forged / "packages" / "original" / "blocks.py"
    if not victim.is_file():
        victim = min(p for p in forged.rglob("*.py") if "packages" in p.parts)
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0x01  # ONE byte
    victim.write_bytes(bytes(data))
    rel = victim.relative_to(forged).as_posix()
    rc, out = lib.sh(
        [D, "pack", "verify", str(forged), "--quick", "--data", "data/t.csv"],
        env=env,
        cwd=str(w),
        timeout=900,
    )
    rep.check("one changed byte makes pack verify FAIL", rc != 0, out[-400:])
    rep.check(f"the message names the file {rel}", rel in out or victim.name in out, out[-600:])
    rep.check("no traceback", lib.TRACE not in out, out[-400:])
    rc, out = lib.sh(
        [D, "pack", "verify", str(w / "packs" / "bm1"), "--quick", "--data", "data/t.csv"],
        env=env,
        cwd=str(w),
        timeout=900,
    )
    rep.check("the untouched pack still verifies", rc == 0, out[-400:])
    return rep.done()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in ("j12", "j13"):
        print("usage: research_pack.py j12|j13", file=sys.stderr)
        sys.exit(2)
    sys.exit({"j12": j12, "j13": j13}[which]())
