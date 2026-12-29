"""Failing tests of hunter `o6-lab` on DLNet 2.19.1 (Training Lab, experiments, remote training).

One function per finding of `o6-lab.md`; each fails on 2.19.1 because of the bug it names.
Run: python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o6-lab.py
Select one with -k lab_09 (a bare number also matches the version in the path).
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests"))

import exp_gate_fixtures as G
import torch
from fakes import FakeMlflow

from dlnet import (
    cli,
    colab,
    colab_runner,
    core,
    exp,
    exp_service,
    manifest,
    mlflow_cli,
    service,
    sweep,
    trials,
)
from dlnet.exp import agents, lifecycle, verdict
from dlnet.exp.errors import ExpError
from dlnet.gitops import project

# a stand-in for the train.py of a package: same flags, same files, no torch (0.1 s an epoch when long)
TRAIN = """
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


def package(root: Path, rel: str = "runs/r/top1_a", hidden: int = 8) -> str:
    """A sealed package; another `hidden` is another network under the same name."""
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.py").write_text(TRAIN)
    arch = {"family": "mlp", "lr": 0.01, "wd": 0.0, "batch": 8, "hidden": hidden}
    (d / "config.yaml").write_text(
        json.dumps({"plugin": "arrays", "arch": arch, "recipe": {"epochs": 1}})
    )
    manifest.seal(d)
    return rel


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")


@pytest.fixture
def lab(tmp_path):
    ws = service.Workspace(tmp_path / "w")
    (ws.root / "data" / "d.csv").write_text("a,y\n1,2\n2,3\n")
    jobs = service.Jobs(ws, 2)
    t = trials.Trials(ws, jobs)
    yield ws, t, sweep.Sweeps(t)
    jobs.shutdown()


def until(read, sec: float = 20.0) -> dict:
    """The record once it has ended, or as it is after `sec` seconds."""
    end = time.monotonic() + sec
    while (got := read())["status"] in ("queued", "running", "pending") and time.monotonic() < end:
        time.sleep(0.1)
    return got


def trained(t: trials.Trials, pkg: str, hp: dict | None = None) -> dict:
    tid = t.start(pkg, "data/d.csv", hp or {"epochs": 1})["id"]
    return until(lambda: t.get(tid))


# ------------------------------------------------------------------------------ experiments


def test_o6_lab_01_a_refused_close_does_not_freeze_the_archive(tmp_path):
    """Was: `exp close` refused because main was dirty, after it had copied the runs to
    runs/archive; the later `exp merge` kept those old files, so the archive of the merged
    experiment (the baseline of the next one) held the numbers from before the fix."""
    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root, values=G.WORSE)
    G.git(root, "checkout", "-q", "main")
    (root / "a.txt").write_text("an edit")
    with pytest.raises(ExpError, match="uncommitted changes"):
        exp.close(root, exp_id, "no gain")
    G.git(root, "checkout", "-q", "--", "a.txt")
    (wt / "fix.txt").write_text("fix")
    G.commit_all(wt, "fix")
    G.write_runs(wt, exp_id, G.BETTER)
    assert exp.merge(root, exp_id)["merged"]
    assert verdict._values(verdict.runs_of(root, exp_id), "val_acc") == G.BETTER


def test_o6_lab_02_a_merged_row_counts_as_best_on_main_without_its_runs(tmp_path):
    """Was: `val_acc=0.9503 vs E001 0.9000 (...)`, the cell `exp merge` writes, was not read as a
    number, so in a fresh clone (runs are not in git) the gate took the weaker E001 as the best."""
    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    assert exp.merge(root, exp_id)["merged"]
    new = tmp_path / "clone"
    G.git(tmp_path, "clone", "-q", "-b", "main", str(root), str(new))
    rows = lifecycle.log_rows(new)
    best = verdict.choose_baseline(new, rows, "E009", "x", "val_acc", "max")
    assert best["best_id"] == exp_id


def test_o6_lab_07_close_does_not_lose_commits_of_a_detached_head(tmp_path):
    """Was: `exp close` removed a worktree on a detached HEAD without a word: the commits made there
    were on no branch any more, also not on the archive branch."""
    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    G.git(wt, "checkout", "-q", "--detach")
    (wt / "work.py").write_text("x = 1\n")
    sha = G.commit_all(wt, "work")
    with contextlib.suppress(ExpError):  # a refusal is fine too
        exp.close(root, exp_id, "no gain")
    assert wt.is_dir() or G.git(root, "for-each-ref", "--contains", sha)


def test_o6_lab_14_a_reused_pid_is_not_a_live_agent(tmp_path):
    """Was: the claim of an agent that died without a release blocked merge as soon as any other
    process got its process id (after a reboot, for example)."""
    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    other = subprocess.Popen(["sleep", "60"])  # started after the claim: not the agent
    try:
        exp.claim_agent(root, exp_id, session="dead", pid=other.pid)
        registry_file = root / ".dlnet" / "registry" / "worktrees.json"
        doc = json.loads(registry_file.read_text())
        doc["worktrees"][exp_id]["agents"][0]["since"] = "2020-01-01T00:00:00+0000"
        registry_file.write_text(json.dumps(doc))
        assert exp.running_in(root, exp_id) == []
    finally:
        other.kill()
        other.wait()


def test_o6_lab_16_two_projects_of_one_name_are_not_guessed(tmp_path):
    """Was: with two registered projects named `lab` the name silently meant the one opened last."""
    for parent in ("a", "b"):
        (tmp_path / parent / "lab").mkdir(parents=True)
        project.open_project(tmp_path / parent / "lab")
    with pytest.raises(service.ServiceError):
        exp_service.resolve_project("lab")


def test_o6_lab_17_a_run_with_null_metrics_does_not_take_the_table_down(tmp_path):
    """Was: one run.json with `"metrics": null` ended `exp status`, `exp validate` and the whole
    experiments table with AttributeError."""
    root = G.make_project(tmp_path)
    exp_id, wt = G.make_exp(root)
    file = wt / "runs" / exp_id / "seed-3" / "run.json"
    info = json.loads(file.read_text())
    file.write_text(json.dumps({**info, "status": "failed", "metrics": None}))
    assert [r["id"] for r in exp.rows(root)] == [exp_id]


def test_o6_lab_19_a_training_in_a_folder_named_mcp_is_not_idle():
    """Was: a path with the part `mcp-lab` made every training of that project count as an MCP
    server that only sits there, so update and merge went on while it trained."""
    train = "/usr/bin/python /home/u/mcp-lab/.dlnet/worktrees/E002/scripts/train.py E002"
    assert not agents.is_idle(train)


def test_o6_lab_21_merge_with_a_tag_when_git_signs_tags(tmp_path, monkeypatch):
    """Was: with `tag.gpgSign=true` in the git settings `exp merge --tag` ended with
    `fatal: no tag message?` (or an open editor, with main locked)."""
    root = G.make_project(tmp_path)
    exp_id, _ = G.make_exp(root)
    G.git(root, "config", "tag.gpgSign", "true")
    monkeypatch.setenv("GIT_EDITOR", "true")
    assert exp.merge(root, exp_id, exp.Options(tag=True))["merged"]


# ------------------------------------------------------------------------------ trials


def test_o6_lab_03_the_default_output_of_design_can_be_trained(lab, monkeypatch):
    """Was: `dlnet design` writes to dlnet_out/ by default and `dlnet trials train --package
    dlnet_out/top1_a` refused it since 2.19.1 (it trained in 2.19.0)."""
    ws, _, _ = lab
    pkg = package(ws.root, "dlnet_out/top1_a")
    monkeypatch.chdir(ws.root)
    argv = ["trials", "train", "--package", pkg, "--data", "data/d.csv", "--epochs", "1"]
    assert cli.main(argv) == 0


def test_o6_lab_08_weights_of_an_old_design_do_not_enter_the_new_package(lab):
    """Was: `trials promote` copied the weights of the network that was designed before into the
    package a second design had written under the same name."""
    ws, t, _ = lab
    pkg = package(ws.root, hidden=8)
    old = trained(t, pkg)
    package(ws.root, hidden=64)
    with pytest.raises(service.ServiceError):
        t.promote(old["id"])


def test_o6_lab_09_two_resumes_at_once_start_one_training(lab, monkeypatch):
    """Was: two resume requests at the same time (a double click) both started: two processes wrote
    one metrics.jsonl and one last.pt, and only the second could be stopped."""
    ws, t, _ = lab
    tid = t.start(package(ws.root), "data/d.csv", {"epochs": 100})["id"]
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


def test_o6_lab_10_sigterm_to_trials_train_stops_the_training(lab):
    """Was: SIGTERM (or a closed terminal) ended `dlnet trials train` and `dlnet sweep run` and left
    the training running, as BUG-011 and BUG-015 did for the servers."""
    ws, _, _ = lab
    argv = [sys.executable, "-m", "dlnet", "trials", "train", "--package", package(ws.root),
            "--data", "data/d.csv", "--epochs", "600", "--workspace", str(ws.root)]  # fmt: skip
    p = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.DEVNULL)
    pid, end = None, time.monotonic() + 40
    while pid is None and time.monotonic() < end:
        time.sleep(0.2)
        for f in (ws.root / "jobs").glob("job-*.json"):
            pid = json.loads(f.read_text()).get("pid")
    assert pid is not None
    p.send_signal(signal.SIGTERM)
    p.wait(20)
    time.sleep(1)
    alive = service.pid_alive(pid)
    if alive:
        os.killpg(pid, signal.SIGKILL)
    assert not alive


def test_o6_lab_11_a_resumed_fp16_run_equals_the_run_that_was_not_stopped(tmp_path, monkeypatch):
    """Was: last.pt did not hold the state of the loss scaler, so a resumed fp16 run started again at
    scale 65536, skipped steps and ended with other weights."""
    from dlnet.zoo import families

    X = np.random.default_rng(0).normal(size=(120, 5)).astype("float32")
    y = X[:, 0] * 3 + X[:, 1]
    y[::17] *= 30  # a few large errors: the first scale overflows
    data = core.prepare(X, y, "regression", seed=0)
    cfg = {"family": "mlp", "width": 8, "depth": 2, "dropout": 0.0}
    cfg = families.complete(cfg, "tabular", (5,), 1)
    real = core.Trainer.fit

    def run(folder, resume=False, stop_after=None):
        monkeypatch.setenv("DLNET_TRACK", str(folder))
        monkeypatch.setenv("DLNET_CKPT_EVERY", "1")
        monkeypatch.setenv("DLNET_RESUME", "1" if resume else "0")
        torch.manual_seed(5)
        model, calls = families.tabular_model(cfg, 5, 1), []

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
    assert run(tmp_path / "cut", resume=True) == whole


def test_o6_lab_12_a_clone_has_the_hyperparameters_of_its_trial(lab):
    """Was: a clone took the learning rate a sweep had promoted into the package since."""
    ws, t, s = lab
    pkg = package(ws.root)
    first = trained(t, pkg, {"epochs": 2})
    sid = s.start([pkg], "data/d.csv", "lr=0.3", driver=False)["id"]
    until(lambda: s.get(sid))
    s.promote(sid)
    clone = t.clone(first["id"])
    lr = clone["hparams"].get("lr")
    assert lr in (None, first["searched"]["lr"])


def test_o6_lab_13_a_trial_of_a_dead_server_is_lost_when_its_pid_is_reused(lab):
    """Was: a trial left `running` by a crash stayed so for ever when an unrelated process had the
    process id of the old server; cancel, resume and delete all refused."""
    ws, t, _ = lab
    tid = trained(t, package(ws.root))["id"]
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


@pytest.mark.parametrize("bad", [{"epochs": 0}, {"epochs": -3}, {"batch": 0}, {"lr": float("nan")}])
def test_o6_lab_20_a_trial_that_cannot_train_is_refused(lab, bad):
    """Was: `trials train --epochs 0` started and failed with "training diverged: no finite
    validation score in 0 epoch(s)"; a sweep refuses the same values (BUG-094)."""
    ws, t, _ = lab
    with pytest.raises(service.ServiceError):
        t.start(package(ws.root), "data/d.csv", bad)


def test_o6_lab_22_an_empty_trial_json_does_not_break_the_sweeps(lab):
    """Was: one unreadable trial.json made `sweep list` and `trials show|delete` end in TypeError."""
    ws, t, s = lab
    sid = s.start([package(ws.root)], "data/d.csv", "lr=0.1", driver=False)["id"]
    tid = until(lambda: s.get(sid))["items"][0]["trial"]
    (t.path(tid) / "trial.json").write_text("")
    assert [r["id"] for r in s.listing(advance=False)] == [sid]


# ------------------------------------------------------------------------------ sweeps


def test_o6_lab_04_a_deleted_trial_does_not_keep_its_slot(lab):
    """Was: a deleted trial counted as running, so a sweep with one local slot waited for ever."""
    ws, t, s = lab
    g = s.start([package(ws.root)], "data/d.csv", "lr=0.001,0.002", driver=False)
    first = g["items"][0]["trial"]
    until(lambda: t.get(first))
    t.delete(first)
    assert until(lambda: s.get(g["id"]), 8)["status"] == "done"


@pytest.mark.parametrize("action", ["cancel", "promote"])
def test_o6_lab_05_cancel_and_promote_survive_a_deleted_trial(lab, action):
    """Was: `sweep cancel` stopped at the first deleted trial and left the others training;
    `sweep promote` refused a finished sweep that `show` ranks."""
    ws, t, s = lab
    long = action == "cancel"
    g = s.start([package(ws.root)], "data/d.csv", "lr=0.001,0.002",
                hparams={"epochs": 300 if long else 1}, local_slots=2, driver=False)  # fmt: skip
    first, second = (i["trial"] for i in g["items"])
    if long:
        t.cancel(first)
    else:
        until(lambda: s.get(g["id"]))
    t.delete(first)
    with contextlib.suppress(service.ServiceError):
        getattr(s, action)(g["id"])
    if long:
        assert until(lambda: t.get(second), 3)["status"] == "cancelled"
    else:
        assert (ws.root / "runs/r/top1_a" / sweep.BEST_FILE).exists()


def test_o6_lab_18_sweep_promote_says_when_the_weights_were_kept(lab, capsys):
    """Was: `sweep promote` printed "weights of tr-... copied" when better weights stayed in place."""
    ws, t, s = lab
    pkg = package(ws.root)
    t.promote(trained(t, pkg, {"lr": 0.4})["id"])
    sid = s.start([pkg], "data/d.csv", "lr=0.001", driver=False)["id"]
    until(lambda: s.get(sid))
    assert cli.main(["sweep", "promote", sid, "--workspace", str(ws.root)]) == 0
    assert (ws.root / pkg / "model.pt").read_text() == "weights of lr 0.4"  # kept
    assert not capsys.readouterr().out.strip().endswith("copied")


# ------------------------------------------------------------------------------ remote


def test_o6_lab_06_a_colab_trial_is_not_a_success_with_half_its_curve(tmp_path, monkeypatch):
    """Was: the last download of metrics.jsonl was tried once and its failure ignored: the trial
    succeeded with the best validation of the last poll, and a sweep ranked it by that number."""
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


def test_o6_lab_15_the_token_of_one_mlflow_server_is_not_sent_to_another(tmp_path, monkeypatch):
    """Was: MLFLOW_TRACKING_URI in the environment replaced the address of `dlnet mlflow set` and kept
    its token: the token of the first server went to the second."""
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
