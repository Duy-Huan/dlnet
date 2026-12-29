"""Trains one trial on a Google Colab machine: `dlnet colab run-trial TRIAL_DIR` (a job of kind "colab").

The job is a small driver that lives on this computer and waits for the remote machine, so it shows up
on the Jobs page with its log, can be stopped like any job, and is found `lost` if the server dies.

    colab new -s NAME --gpu T4            the machine (billed in compute units while it exists)
    colab upload                          bundle.zip: the package (train.py, core.py, model.py, config.yaml)
                                          and the data file; the data leaves this computer for Google
    colab exec -f remote.py --timeout 0   unzips and runs the package's train.py with DLNET_TRACK set,
                                          streams its output into this job's log
    colab download (every 20 s)           metrics.jsonl, so the dashboard shows the curves as they grow
    colab download (at the end)           metrics.jsonl, last.pt, model.pt, preprocess.json
    colab stop -s NAME                    always, also after an error or when this job is stopped

A Colab session can be cut by Google; then the exec ends with an error and the trial is `failed`
with what had been downloaded kept. A trial that ended that way is cloned, not resumed.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
import zipfile
from functools import partial
from pathlib import Path

from . import colab

POLL_SECONDS = 20
RETRY_SECONDS = 10  # between the tries of a step that must not be lost: fetch the weights, stop
SAVED = "[remote] saved:"  # the last line of the remote script names the files of train.py
WEIGHTS = ("model.pt", "preprocess.json")
REMOTE = """\
import os, subprocess, sys, zipfile
root, out = "/content/trial", "/content/trial_out"
os.makedirs(out, exist_ok=True)
zipfile.ZipFile("/content/bundle.zip").extractall(root)
env = dict(os.environ, DLNET_TRACK=out, PYTHONUNBUFFERED="1")
p = subprocess.Popen([sys.executable, "train.py", *{argv!r}], cwd=root + "/package", env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
code = p.wait()
if code:
    raise RuntimeError(f"train.py exited with code {{code}}")
print({saved!r}, *(f for f in {weights!r} if os.path.exists(root + "/package/" + f)), flush=True)
"""


def say(msg: str) -> None:
    print(f"[colab] {msg}", flush=True)


def bundle(d: Path, t: dict, ws_root: Path) -> tuple[Path, list[str]]:
    """bundle.zip with the package and the data; returns it and the remote train.py arguments."""
    z = d / "bundle.zip"
    argv = ["--data", "/content/trial/data/" + Path(t["data"]).name]
    gt = (t.get("hparams") or {}).get("gt")
    gt_name = Path(gt).name if gt else ""
    if gt_name == Path(t["data"]).name:  # cube/scene.mat and gt/scene.mat share one folder there
        gt_name = "gt-" + gt_name
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted((d / "package").rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                zf.write(f, "package/" + f.relative_to(d / "package").as_posix())
        zf.write(ws_root / t["data"], "data/" + Path(t["data"]).name)
        if gt:
            zf.write(ws_root / gt, "data/" + gt_name)
    flags = {"target": "--target", "x_key": "--x-key", "y_key": "--y-key", "cube_key": "--cube-key",
             "gt_key": "--gt-key", "epochs": "--epochs", "seed": "--seed", "amp": "--amp", "lr": "--lr",
             "wd": "--wd", "batch": "--batch"}  # fmt: skip
    for k, v in (t.get("hparams") or {}).items():
        if k in flags:
            argv += [flags[k], str(v)]
        elif k == "gt":
            argv += ["--gt", "/content/trial/data/" + gt_name]
    return z, argv  # device is the remote default (auto): the GPU of the session


def _download(name: str, remote: str, local: Path) -> bool:
    """Download into a temporary file and replace: a reader never sees half a file."""
    part = local.with_name(local.name + ".part")
    code, _ = colab.run(["download", "-s", name, remote, str(part)], 180)
    if code == 0 and part.exists():
        part.replace(local)
        return True
    part.unlink(missing_ok=True)
    return False


def _try(step, times: int = 3) -> bool:
    """`step()` until it is true, a few times: a dropped connection must not cost the result."""
    for n in range(times):
        if n:
            time.sleep(RETRY_SECONDS)
        if step():
            return True
    return False


def _poller(name: str, d: Path, stop: threading.Event) -> None:
    while not stop.wait(POLL_SECONDS):
        _download(name, "/content/trial_out/metrics.jsonl", d / "metrics.jsonl")


def _train_on_session(
    d: Path, t: dict, ws_root: Path, name: str, gpu: str, save, stop, state: dict
) -> int:
    """Create the session, upload the bundle, train, fetch the results. `state["created"]` tells the
    caller whether a session may be left behind to stop. Returns the exit code of the run."""
    say(f"creating session {name} ({gpu}); compute units are used until it is stopped")
    state["created"] = (
        True  # a stop during `new` may leave a session behind: the final stop covers it
    )
    c, out = colab.run(["new", "-s", name, *([] if gpu.lower() == "cpu" else ["--gpu", gpu])], 600)
    print(out.strip(), flush=True)
    if c != 0:
        # no answer in time (124) says nothing about the machine: it may run and use units
        state["created"] = c == 124
        say("could not create the session (Colab terms not accepted yet? no units? see above)")
        return 3
    save(stage="upload")
    z, argv = bundle(d, t, ws_root)
    say(f"uploading {z.stat().st_size / 1e6:.1f} MB (the package and the data go to Google)")
    c, out = colab.run(["upload", "-s", name, str(z), "/content/bundle.zip"], 1800)
    print(out.strip(), flush=True)
    z.unlink(missing_ok=True)
    if c != 0:
        return 4
    remote = d / "remote.py"
    script = REMOTE.format(argv=argv, saved=SAVED, weights=WEIGHTS)
    remote.write_text(script, encoding="utf-8")
    save(stage="train")
    say("training")
    poller = threading.Thread(target=_poller, args=(name, d, stop), daemon=True)
    poller.start()
    saved: list[str] = []
    p = colab.popen(["exec", "-s", name, "-f", str(remote), "--timeout", "0"], stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)  # fmt: skip
    assert p.stdout is not None  # stdout=PIPE above
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if line.startswith(SAVED):
                saved = line.removeprefix(SAVED).split()
        code = p.wait()
    except KeyboardInterrupt:
        p.kill()
        raise
    stop.set()
    save(stage="fetch")
    say("fetching the results")
    poller.join()  # its last download may still run: an older file must not replace the last one
    metrics = d / "metrics.jsonl"
    get = partial(_download, name, "/content/trial_out/metrics.jsonl", metrics)
    # the poller had some of it: the rest exists (a train.py that writes no metrics never gives any)
    if not _try(get, 3 if code == 0 else 1) and code == 0 and metrics.exists():
        say(
            "could not fetch the last epochs of metrics.jsonl: the scores here are not the final ones; train again"
        )
        code = 5
    _download(name, "/content/trial_out/last.pt", d / "last.pt")
    if code == 0:
        for f in saved:
            get = partial(_download, name, "/content/trial/package/" + f, d / "package" / f)
            if not _try(get):
                say(f"could not fetch {f}: the scores are here, the weights are not; train again")
                code = 5
    from . import mlflow_cli

    line = mlflow_cli.sync_quietly(
        ws_root, d, t.get("name") or d.name, None if code == 0 else "FAILED"
    )
    if (
        line
    ):  # the Colab machine cannot reach your MLflow server: the results are recorded from here
        say(line)
    return code


def _stop_session(name: str) -> None:
    said = [""]

    def stop() -> bool:
        c, said[0] = colab.run(["stop", "-s", name], 120)
        return c == 0 or "No session named" in said[0]  # it is gone already

    say("session stopped" if _try(stop) else f"could not stop the session {name}: {said[0].strip()[-200:]} "
        "(stop it from the Lab page or `colab stop`: it still uses compute units)")  # fmt: skip


def main(trial_dir: str) -> int:
    d = Path(trial_dir)
    t = json.loads((d / "trial.json").read_text(encoding="utf-8"))
    ws_root = d.parent.parent
    opts = t.get("colab") or {}
    name, gpu = opts.get("session") or f"dlnet-{t['id'][-11:]}", opts.get("gpu") or "T4"
    info = {"session": name, "gpu": gpu, "started": time.time(), "finished": None, "stage": "new"}

    def save(**kw):
        info.update(kw)
        (d / "colab.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    def stop_requested(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop_requested)
    save()
    state = {"created": False}
    stop = threading.Event()
    try:
        return _train_on_session(d, t, ws_root, name, gpu, save, stop, state)
    except KeyboardInterrupt:
        say("stopped")
        return 130
    finally:
        signal.signal(
            signal.SIGTERM, signal.SIG_IGN
        )  # a second stop request must not cut the session stop short
        stop.set()
        if state["created"]:
            _stop_session(name)
        save(stage="done", finished=time.time())
        signal.signal(
            signal.SIGTERM, previous
        )  # in-process callers (tests, the CLI) get their handler back


if __name__ == "__main__":  # pragma: no cover - the CLI calls main()
    sys.exit(main(sys.argv[1]))
