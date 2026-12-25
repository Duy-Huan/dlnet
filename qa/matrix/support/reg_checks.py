"""REG_BUG_<nnn>: the bug, as a black-box check on the INSTALLED product (what a user types).

    reg_checks.py 033 | 035 | 038 | 046 | 047 | 049 | 051 | 053 | 055 | 057 | 087 | 089 | 090 | 092 | 093 | 094 | 095

Each check is the shortest thing a person does that showed the bug. It must be RED on the release
that had the bug and GREEN on the release that fixed it: the table in `qa/regression.md` says which
release rpms were used to prove that. A check never needs a GPU, a real agent or a network.
"""

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import lib

D = lib.DLNET


def setup(tag: str):
    rep = lib.Report(f"REG_BUG_{tag}")
    w = Path(os.environ["SCRATCH"]) / f"reg{tag}"
    w.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DLNET_WORKSPACE": str(w / "ws")}
    return rep, w, env


def project(rep, w, env, name="proj") -> Path:
    for k, v in (("user.email", "qa@example.invalid"), ("user.name", "QA")):
        lib.sh(["git", "config", "--global", k, v], env=env)
    p = w / name
    rc, out = lib.sh([D, "project", "new", str(p), "--git"], env=env, timeout=300)
    rep.check("project new --git", rc == 0, out[-300:])
    return p


def exp_start(rep, p, env, text="idea") -> str:
    rc, out = lib.sh([D, "exp", "start", text, "--repo", str(p)], env=env, timeout=300)
    m = re.search(r"^(E\d+):", out, re.MULTILINE)
    rep.check("exp start", rc == 0 and m, out[-300:])
    return m.group(1) if m else "E001"


def b033():
    """BUG-033: the project template's train script has no seeds, so no experiment passes the gate.
    The option lives in `src/<pkg>/cli.py` (scripts/train.py only calls it), so both are read."""
    rep, w, env = setup("033")
    p = project(rep, w, env)
    src = lib.slurp(p / "scripts" / "train.py") + "".join(
        lib.slurp(f) for f in sorted((p / "src").glob("*/cli.py"))
    )
    rep.check(
        "the template's train script takes --seeds (scripts/train.py or src/<pkg>/cli.py)",
        "--seeds" in src,
        "no --seeds in the template's train script",
    )
    cfg = lib.slurp(p / "configs" / "base.yaml")
    rep.check("configs/base.yaml lists seeds", "seeds" in cfg, cfg[:200])
    return rep.done()


def b035():
    """BUG-035: an agent pinned to an experiment can neither commit nor train: `dlnet exp` has no such action."""
    rep, _, env = setup("035")
    _rc, out = lib.sh([D, "exp", "--help"], env=env)
    rep.check("`dlnet exp` offers commit", "commit" in out and "train" in out, out[:400])
    return rep.done()


def b038():
    """BUG-038: `project check` printed 'FAILED (1 errors)' and nothing else."""
    rep, w, env = setup("038")
    p = project(rep, w, env)
    (p / "data" / "manifest.json").unlink(missing_ok=True)
    rc, out = lib.sh([D, "project", "check", "--repo", str(p)], env=env, cwd=str(p))
    rep.check("project check fails", rc != 0, out[-200:])
    rep.check(
        "one line names the error and the file",
        re.search(r"error: .*manifest", out) is not None,
        out[-300:],
    )
    return rep.done()


def b046():
    """BUG-046: `dlnet mlflow set http://host:5000` ended with a traceback (the address was ignored)."""
    rep, w, env = setup("046")
    rc, out = lib.sh(
        [D, "mlflow", "set", "http://127.0.0.1:9", "--workspace", str(w / "ws")], env=env
    )
    rep.check(
        "the address after `set` is used", "127.0.0.1:9" in out and lib.TRACE not in out, out[-400:]
    )
    rc, out = lib.sh([D, "mlflow", "set", "--workspace", str(w / "ws")], env=env)
    rep.check(
        "no address: one line, no traceback",
        rc != 0 and lib.TRACE not in out and out.strip(),
        out[-400:],
    )
    lib.sh([D, "mlflow", "off", "--workspace", str(w / "ws")], env=env)
    return rep.done()


def has_torch() -> bool:
    """Whether the python3 that `exp train` finds on the PATH can run the template's training."""
    rc, _ = lib.sh(
        ["python3", "-c", "import numpy, torch"],
        timeout=120,
    )
    return rc == 0


def b047():
    """BUG-047: `dlnet exp train --seeds 1,2,3` handed '1,2,3' in one piece to scripts/train.py.
    The comma list is judged alone ("invalid int value"); the training itself only runs when the
    python3 of the PATH has numpy and torch, else it says what was not checked (a missing module is
    not the bug)."""
    rep, w, env = setup("047")
    p = project(rep, w, env)
    e = exp_start(rep, p, env)
    rc, out = lib.sh(
        [D, "exp", "train", e, "--seeds", "1,2,3", "--repo", str(p)],
        env=env,
        cwd=str(p),
        timeout=900,
    )
    rep.check("the comma list is accepted", "invalid int value" not in out, out[-500:])
    if has_torch():
        rep.check("the training ran", rc == 0 and lib.TRACE not in out, out[-500:])
    else:
        lib.say("1 NOTE not checked: the training itself (python3 has no numpy and torch here)")
    return rep.done()


def b049():
    """BUG-049: the search progress went to stdout, so a log file showed nothing until the end."""
    rep, w, env = setup("049")
    data = lib.make_data("tab-binary", str(w / "ws" / "data"))
    argv = lib.design_argv(data, str(w / "ws" / "runs" / "a"), budget="12s")
    p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=600, check=False)
    rep.check("the design finishes", p.returncode == 0, p.stderr[-300:])
    rep.check("no [search] line on stdout", "[search]" not in p.stdout, p.stdout[:300])
    rep.check("the progress is on stderr", "[search]" in p.stderr, p.stderr[-300:])
    return rep.done()


def b051():
    """BUG-051: a trial killed before its first epoch ended could not be resumed."""
    rep, w, env = setup("051")
    data = lib.make_data("tab-binary", str(w / "ws" / "data"))
    out = w / "ws" / "runs" / "a"
    rc, o = lib.sh(lib.design_argv(data, str(out), budget="10s"), env=env, timeout=600)
    pk = sorted(out.glob("top*"))
    rep.check("a design to train", rc == 0 and pk, o[-300:])
    if not pk:
        return rep.done()
    train = [D, "trials", "train", "--workspace", str(w / "ws"), "--package", str(pk[0]), "--data", data["path"],
             "--target", "y", "--epochs", "400", "--json"]  # fmt: skip
    verdict, old = None, set()
    for tries in range(8):
        proc = lib.spawn(train, env=env, log=str(w / f"train{tries}.log"))
        end, trial = time.time() + 60, None
        while (
            time.time() < end and trial is None
        ):  # the trial folder shows up before the first epoch ends
            time.sleep(0.05)
            trial = next(
                (f.parent for f in (w / "ws").rglob("trial.json") if f.parent.name not in old), None
            )
        lib.stop(proc, signal.SIGKILL, wait=15)
        time.sleep(0.5)
        if trial is None:
            continue
        old.add(trial.name)
        if not (trial / "last.pt").exists() and '"epoch"' not in lib.slurp(trial / "metrics.jsonl"):
            verdict = trial  # killed before its first epoch ended
            break
    if verdict is None:
        print("SKIP the kill could not be timed before the first epoch ended (a fast machine)")
        return rep.done()
    rc, o = lib.sh(
        [D, "trials", "resume", verdict.name, "--workspace", str(w / "ws"), "--json"],
        env=env,
        timeout=900,
    )
    rep.check(
        "a trial killed before its first epoch is resumed",
        "no checkpoint" not in o and lib.TRACE not in o,
        o[-400:],
    )
    lib.sh([D, "trials", "cancel", verdict.name, "--workspace", str(w / "ws")], env=env, timeout=60)
    return rep.done()


def b053():
    """BUG-053: an agent without a shell had no way to run the checks the project asks for before a training."""
    rep, w, env = setup("053")
    p = project(rep, w, env)
    e = exp_start(rep, p, env)
    rc, out = lib.sh([D, "exp", "check", e, "--repo", str(p)], env=env, cwd=str(p), timeout=600)
    full = rc == 0 and "tests" in out and "project_check" in out
    # a python3 without pytest cannot run the project's tests: the command still exists and its
    # project_check passed (what was not checked is said below)
    partial = (
        "pytest is not installed" in out
        and re.search(r"project_check\s+ok", out) is not None
        and "tests" in out
    )
    rep.check(
        "`dlnet exp check` exists and passes on a fresh experiment", full or partial, out[-400:]
    )
    if partial and not full:
        lib.say("1 NOTE not checked: the project's tests (python3 has no pytest here)")
    return rep.done()


def b055():
    """BUG-055: the dashboard dies hard during a trial; with no init (PID 1 collects no orphans) the
    dead trial stayed `running` and could not be resumed. The journey J3 is exactly that, run repeatedly."""
    rep, _w, env = setup("055")
    runs = int(os.environ.get("QA_BUG055_RUNS", "20"))
    bad = 0
    for i in range(runs):
        rc, out = lib.sh(
            [D, "run-script", f"{os.environ['SUPPORT']}/journey.py", "J3", "ui"],
            env=env,
            timeout=1500,
        )
        ok = rc == 0 and "is running: stop it before resuming" not in out
        bad += not ok
        rep.check(f"J3 through the dashboard, run {i + 1} of {runs}", ok, out[-500:])
    lib.say(f"1 PID 1 is {Path('/proc/1/comm').read_text().strip()}")
    return rep.done()


def b057():
    """BUG-057: the FLOP counter failed on a view of a parameter (`attn_pool`), so a design ended with a
    traceback after the search. Black box: the toolbox counts the FLOPs of the op, and a design with a
    fixed seed on a sequence dataset ends with exit 0. (The design cannot be forced to contain
    `attn_pool` from the command line; the toolbox row is the exact one.)"""
    import json

    rep, w, env = setup("057")
    rc, out = lib.sh([D, "toolbox", "doc", "nn.attn_pool", "--json"], env=env, timeout=300)
    try:
        doc = json.loads(out[out.index("{") :])
    except ValueError:
        doc = {}
    rep.check(
        "the toolbox counts the FLOPs of attn_pool",
        rc == 0 and isinstance(doc.get("flops"), int) and doc["flops"] > 0,
        f"flops={doc.get('flops')!r} {out[-200:]}",
    )
    data = lib.make_data("timeseries", str(w / "data"))
    argv = lib.design_argv(data, str(w / "out"), budget="40s", seed=0) + [
        "--zoo",
        "40",
        "--no-zoo-presets",
    ]
    rc, out = lib.sh(argv, env=env, timeout=900)
    rep.check(
        "design with a fixed seed ends with exit 0 and no traceback",
        rc == 0 and "Traceback" not in out,
        out[-400:],
    )
    return rep.done()


CHECKS = {
    "033": b033,
    "035": b035,
    "038": b038,
    "046": b046,
    "047": b047,
    "049": b049,
    "051": b051,
    "053": b053,
    "055": b055,
    "057": b057,
}

try:  # the data defects of 2.19.0 live in reg_data.py
    import reg_data

    CHECKS.update(reg_data.CHECKS)
except ImportError:  # pragma: no cover - the file is uploaded with this one
    pass

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        print(f"usage: reg_checks.py {'|'.join(CHECKS)}", file=sys.stderr)
        sys.exit(2)
    sys.exit(CHECKS[sys.argv[1]]())
