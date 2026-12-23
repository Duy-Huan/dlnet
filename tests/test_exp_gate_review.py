"""Regression tests for the review of the merge gate: a verdict must never pass a non-result.

Every test here was red on the first version of the gate (commit 1cdf7a4): runs that disappeared
silently, seeds that only one side had, a guessed direction of the metric, a test metric used to
decide, code that changed after the runs, the program that runs the tests, a kill between moving
main and updating its checkout, a baseline chosen below the best, and a log row that was missing."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from exp_gate_fixtures import BASE, BETTER, git, make_exp, make_project, write_runs

import dlnet
from dlnet import exp
from dlnet.exp import gate, verdict
from dlnet.gitops import guard
from dlnet.gitops import project as gproject
from dlnet.project import explog

pytestmark = pytest.mark.regression


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    return make_project(tmp_path)


def step(report, name):
    return next(s for s in report["steps"] if s["name"] == name)


def baseline_seeds(gp: Path, values: dict[int, float]) -> None:
    first = json.loads((gp / "runs" / "E001" / "seed-1" / "run.json").read_text())
    write_runs(gp, "E001", values, commit=first["commit"], exp_name="", branch="main")


def edit_run(path: Path, **changes) -> None:
    info = json.loads(path.read_text())
    info.update(changes)
    path.write_text(json.dumps(info))


# ------------------------------------------------------------------------------------ 1. no silent run


def with_fourth_seed(gp, wt, exp_id, mutate):
    baseline_seeds(gp, {4: 0.90})
    write_runs(wt, exp_id, {4: 0.95}, branch="b")
    mutate(wt / "runs" / exp_id / "seed-4" / "run.json")


CASES = {
    "nan": (lambda f: edit_run(f, metrics={"val_acc": float("nan")}), "is nan"),
    "no metric": (lambda f: edit_run(f, metrics={"test_acc": 0.9}), "has no val_acc"),
    "text metric": (lambda f: edit_run(f, metrics={"val_acc": "high"}), "has no val_acc"),
    "no seed": (lambda f: edit_run(f, seed=None), "no integer seed"),
    "text seed": (lambda f: edit_run(f, seed="4"), "no integer seed"),
    "unreadable": (lambda f: f.write_text("{not json"), "cannot be parsed"),
    "not finished": (lambda f: edit_run(f, status="failed"), "not 'done'"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_a_run_that_cannot_be_counted_fails_step_5_and_is_named(gp, name):
    exp_id, wt = make_exp(gp)
    mutate, words = CASES[name]
    with_fourth_seed(gp, wt, exp_id, mutate)
    report = exp.validate(gp, exp_id)
    five = step(report, "runs")
    assert five["status"] == "failed" and not report["ok"]
    assert "seed-4/run.json" in five["message"] and words in five["message"], five["message"]


def test_a_seed_trained_twice_is_named_with_both_runs(gp):
    exp_id, wt = make_exp(gp)
    write_runs(wt, exp_id, {3: 0.50}, branch="b")
    twin = wt / "runs" / exp_id / "again"
    twin.mkdir()
    (twin / "run.json").write_text((wt / "runs" / exp_id / "seed-3" / "run.json").read_text())
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "seed 3 appears twice" in five["message"]
    assert "again/run.json" in five["message"] and "seed-3/run.json" in five["message"]


def test_a_bad_run_of_the_baseline_fails_step_5_too(gp):
    exp_id, _ = make_exp(gp)
    edit_run(gp / "runs" / "E001" / "seed-2" / "run.json", metrics={"val_acc": float("nan")})
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "runs/E001/seed-2/run.json" in five["message"]
    assert "baseline" in five["message"]


def test_an_unreadable_run_of_the_baseline_is_named_once(gp):
    exp_id, _ = make_exp(gp)
    (gp / "runs" / "E001" / "seed-3" / "run.json").write_text("{")
    five = step(exp.validate(gp, exp_id), "runs")
    assert (
        five["status"] == "failed" and "baseline run: run.json cannot be parsed" in five["message"]
    )
    assert five["message"].count("runs/E001/seed-3/run.json") == 1


def test_the_runs_listing_shows_a_run_it_cannot_read(gp):
    exp_id, wt = make_exp(gp)
    (wt / "runs" / exp_id / "seed-3" / "run.json").write_text("{")
    listed = {r["path"]: r for r in exp.runs(gp, exp_id)}
    broken = listed[f"runs/{exp_id}/seed-3/run.json"]
    assert broken["status"] == "unreadable" and "error" in broken and broken["seed"] is None


# ------------------------------------------------------------------------------------ 2. same seeds


def test_extra_seeds_that_the_baseline_lacks_fail_and_say_which_to_train(gp):
    exp_id, wt = make_exp(gp)
    write_runs(wt, exp_id, dict.fromkeys(range(5, 12), 0.60), branch="b")
    report = exp.validate(gp, exp_id)
    four = step(report, "verdict")
    assert four["status"] == "failed" and not report["ok"]
    assert report["verdict"]["verdict"] == "seeds_differ"
    assert "the baseline E001 lacks seeds [5, 6, 7, 8, 9, 10, 11]" in four["message"]
    assert report["verdict"]["mean_exp"] is None and report["verdict"]["delta"] is None
    assert "val_acc 0.6995" not in four["message"]
    assert exp.registry.get(gp, exp_id).get("validations", 0) == 0


def test_seeds_that_only_the_baseline_has_fail_too(gp):
    exp_id, _ = make_exp(gp)
    baseline_seeds(gp, {4: 0.91})
    four = step(exp.validate(gp, exp_id), "verdict")
    assert four["status"] == "failed" and "E002 lacks seeds [4]" in four["message"]


def test_the_same_seeds_still_decide(gp):
    exp_id, _ = make_exp(gp)
    report = exp.validate(gp, exp_id)
    assert report["verdict"]["verdict"] == "better" and report["verdict"]["exp_seeds"] == [1, 2, 3]


# ------------------------------------------------------------------------------------ 3. direction


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("val_acc", "max"), ("val_oa", "max"), ("val_f1", "max"), ("val_psnr", "max"),
        ("val_cancer_auc", "max"), ("val_power_acc", "max"), ("val_mIoU", "max"),
        ("val_loss", "min"), ("val_sam", "min"), ("val_ergas", "min"), ("val_rmse", "min"),
        ("val_wer", "min"), ("val_cer", "min"), ("val_mae.x", "min"), ("val-ece", "min"),
    ],
)  # fmt: skip
def test_the_direction_of_a_metric_comes_from_whole_words(name, mode):
    assert verdict.metric_mode(name) == mode


@pytest.mark.parametrize("name", ["val_foo", "val_score", "val_acc_loss", "val_samples", "val"])
def test_a_metric_whose_direction_is_not_known_is_refused(name):
    with pytest.raises(exp.ExpError, match=r"--mode max\|min or metric_mode in dlnet.project.yaml"):
        verdict.metric_mode(name)


def test_an_explicit_direction_settles_an_unknown_name():
    assert verdict.metric_mode("val_foo", "min") == "min"
    assert verdict.metric_mode("val_foo", None, "max") == "max"
    assert verdict.metric_mode("val_acc", "min") == "min"  # the user's word is final
    assert verdict.mode_words("max") == "higher is better"
    assert verdict.mode_words("min") == "lower is better"


def test_an_angle_that_grew_is_worse_and_the_report_says_which_way_is_better(gp):
    exp_id, wt = make_exp(gp)
    for tree, values in (
        (gp / "runs" / "E001", (2.0, 2.1, 2.05)),
        (wt / "runs" / exp_id, (5.0, 5.2, 5.1)),
    ):
        for seed, value in zip((1, 2, 3), values, strict=True):
            edit_run(tree / f"seed-{seed}" / "run.json", metrics={"val_sam": value})
    report = exp.validate(gp, exp_id, exp.Options(metric="val_sam"))
    four = step(report, "verdict")
    assert report["verdict"]["verdict"] == "worse" and four["status"] == "failed"
    assert "lower is better" in four["message"]
    assert report["mode"] == "min"


def test_the_report_names_the_direction_of_a_good_result(gp):
    exp_id, _ = make_exp(gp)
    assert "higher is better" in step(exp.validate(gp, exp_id), "verdict")["message"]


def test_an_unknown_metric_name_is_a_failure_of_step_4_not_a_guess(gp):
    exp_id, wt = make_exp(gp)
    for tree in (gp / "runs" / "E001", wt / "runs" / exp_id):
        for file in tree.rglob("run.json"):
            edit_run(file, metrics={"val_foo": 1.0})
    four = step(exp.validate(gp, exp_id, exp.Options(metric="val_foo")), "verdict")
    assert four["status"] == "failed" and "--mode max|min" in four["message"]
    gproject.update_config(gp, {"metric_mode": "max"})
    assert exp.validate(gp, exp_id, exp.Options(metric="val_foo"))["mode"] == "max"


# ------------------------------------------------------------------------------------ 4. validation only


@pytest.mark.parametrize("name", ["oa_test", "train_acc", "OA", "test_acc", "accuracy", "tval_acc"])
def test_only_a_validation_metric_decides(gp, name):
    runs = [{"status": "done", "metrics": {name: 0.9, "val_acc": 0.9}, "path": "r", "seed": 1}]
    with pytest.raises(exp.ExpError, match=r"not a validation metric \(val_\*\)"):
        verdict.pick_metric(gp, runs, name)
    gproject.update_config(gp, {"metric": name})
    with pytest.raises(exp.ExpError, match="not a validation metric"):
        verdict.pick_metric(gp, runs)


def test_the_validation_prefixes_that_are_accepted(gp):
    for name in ("val_acc", "val.acc", "val-acc", "validation_acc"):
        assert verdict.pick_metric(gp, [], name, "max")[0] == name


def test_a_test_metric_fails_step_4_with_the_reason(gp):
    exp_id, _ = make_exp(gp)
    four = step(exp.validate(gp, exp_id, exp.Options(metric="oa_test", mode="max")), "verdict")
    assert four["status"] == "failed" and "never used to decide" in four["message"]


# ------------------------------------------------------------------------------------ 5. same code


def change(wt: Path, rel: str, text: str = "x") -> str:
    path = wt / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", f"touch {rel}")
    return git(wt, "rev-parse", "--short", "HEAD")


def test_code_that_changed_after_the_runs_is_not_the_code_that_was_measured(gp):
    exp_id, wt = make_exp(gp)
    sha = change(wt, "src/lab/model_v2.py", "changed after training")
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed"
    assert f"trained before src/lab/model_v2.py changed in {sha}: train again" in five["message"]
    assert exp.merge(gp, exp_id)["merged"] is False


def test_a_changed_config_is_a_changed_experiment(gp):
    exp_id, wt = make_exp(gp)
    cfg = wt / "configs" / "exp" / f"{exp_id}.yaml"
    change(wt, f"configs/exp/{exp_id}.yaml", cfg.read_text() + "train:\n  lr: 0.5\n")
    assert (
        "trained before configs/exp/E002.yaml changed"
        in step(exp.validate(gp, exp_id), "runs")["message"]
    )


@pytest.mark.parametrize(
    "rel", ["README.md", "doc/notes.md", "docs/a.md", "tests/test_more.py", "paper/figures/f.txt",
            "experiments/NOTES.md", "AGENTS.md", ".agents/memory.md"],
)  # fmt: skip
def test_documents_tests_and_notes_may_change_after_the_runs(gp, rel):
    exp_id, wt = make_exp(gp)
    text = "def test_more():\n    assert True\n" if rel.endswith(".py") else "words"
    change(wt, rel, text)
    assert step(exp.validate(gp, exp_id), "runs")["status"] == "ok"


def test_three_seeds_from_three_versions_of_the_code_do_not_pass(gp):
    exp_id, wt = make_exp(gp, values={1: 0.951})
    change(wt, "src/lab/v2.py")
    write_runs(wt, exp_id, {2: 0.959, 3: 0.941}, branch="b")
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "seed-1/run.json" in five["message"]
    assert "seed-2" not in five["message"] and "seed-3" not in five["message"]


def test_main_changing_the_code_since_the_runs_is_a_note_not_a_failure(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    (gp / "src").mkdir(exist_ok=True)
    (gp / "src" / "main_side.py").write_text("main changed this")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "main changes code")
    git(gp, "checkout", "-q", "dev")
    assert exp.update(gp, exp_id)["ok"]
    report = exp.validate(gp, exp_id)
    assert step(report, "runs")["status"] == "ok" and report["ok"], report["steps"]
    note = next(n for n in report["notes"] if "main changed" in n)
    assert "src/main_side.py" in note
    exp.merge(gp, exp_id)
    assert "src/main_side.py" in git(gp, "log", "-1", "--format=%B", "main")


def test_a_conflict_resolution_in_an_update_counts_as_the_experiments_own_change(gp):
    exp_id, wt = make_exp(gp)
    change(wt, "shared.py", "experiment version")
    write_runs(wt, exp_id, {1: 0.951, 2: 0.959, 3: 0.941}, branch="b")
    git(gp, "checkout", "-q", "main")
    (gp / "shared.py").write_text("main version")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "main shared")
    git(gp, "checkout", "-q", "dev")
    assert not exp.update(gp, exp_id)["ok"]
    (wt / "shared.py").write_text("resolved by hand")
    git(wt, "add", "shared.py")
    git(wt, "commit", "-qm", "resolve")
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "trained before shared.py changed" in five["message"]


# ------------------------------------------------------------------------------------ 6. the python


def fake_interpreter(tmp_path: Path, script: str) -> str:
    path = tmp_path / "fakepython"
    path.write_text("#!/bin/sh\n" + script + "\n")
    path.chmod(0o755)
    return str(path)


def test_the_installed_program_is_never_used_to_run_pytest(gp, monkeypatch, tmp_path):
    exp_id, _ = make_exp(gp)
    frozen = tmp_path / "opt" / "dlnet"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(frozen))
    two = step(exp.validate(gp, exp_id), "tests")
    assert two["status"] == "ok", two["message"]
    assert two["details"]["command"][0] != str(frozen)
    assert two["details"]["python_source"] == "python3 on PATH"


def test_no_python_for_the_tests_is_a_clear_failure(gp, monkeypatch):
    import shutil

    exp_id, _ = make_exp(gp)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    two = step(exp.validate(gp, exp_id), "tests")
    assert two["status"] == "failed" and "no python to run the project's tests" in two["message"]
    assert ".venv" in two["fix"] and "--python" in two["fix"]


def test_the_project_environment_comes_before_the_one_that_runs_dlnet(gp, tmp_path):
    exp_id, _ = make_exp(gp)
    (gp / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, gp / ".venv" / "bin" / "python")
    two = step(exp.validate(gp, exp_id), "tests")
    assert two["details"]["command"][0] == str(gp / ".venv" / "bin" / "python")
    assert two["details"]["python_source"] == "the project's .venv"
    other = fake_interpreter(tmp_path, f'exec {sys.executable} "$@"')
    gproject.update_config(gp, {"test_python": other})
    two = step(exp.validate(gp, exp_id), "tests")
    assert (
        two["details"]["command"][0] == other
        and "dlnet.project.yaml" in two["details"]["python_source"]
    )
    two = step(exp.validate(gp, exp_id, exp.Options(python=sys.executable)), "tests")
    assert (
        two["details"]["command"][0] == sys.executable
        and two["details"]["python_source"] == "--python"
    )


def test_a_python_without_pytest_says_how_to_install_it(gp, tmp_path):
    exp_id, _ = make_exp(gp)
    bare = fake_interpreter(tmp_path, 'echo "No module named pytest" >&2; exit 1')
    two = step(exp.validate(gp, exp_id, exp.Options(python=bare)), "tests")
    assert two["status"] == "failed" and "pytest is not installed in" in two["message"]
    assert "pip install" in two["fix"] and bare in two["message"]


def test_the_project_python_helper_on_windows_layout(gp, monkeypatch):
    (gp / ".venv" / "Scripts").mkdir(parents=True)
    (gp / ".venv" / "Scripts" / "python.exe").write_text("")
    monkeypatch.setattr(gate, "IS_WINDOWS", True)
    argv, source = gate.project_python(gp, exp.Options())
    assert argv == [str(gp / ".venv" / "Scripts" / "python.exe")] and "venv" in source


# ------------------------------------------------------------------------------------ 7. killed in between


KILLED = """
import os, signal, sys
from dlnet import exp
from dlnet.exp import landing, mergetree
die = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)
mergetree.sync_checkout = die
real, start = landing.registry.update, mergetree.rev(sys.argv[1], "refs/heads/main")
# the bookkeeping of the registry comes right after main moved (no checkout to sync)
landing.registry.update = lambda *a, **k: (
    die() if mergetree.rev(sys.argv[1], "refs/heads/main") != start else real(*a, **k)
)
exp.merge(sys.argv[1], sys.argv[2])
"""


def kill_a_merge(gp: Path, exp_id: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(Path(dlnet.__file__).parent.parent)}
    res = subprocess.run([sys.executable, "-c", KILLED, str(gp), exp_id], env=env, cwd=gp.parent,
                         capture_output=True, text=True, check=False)  # fmt: skip
    assert res.returncode == -signal.SIGKILL, res.stderr


def test_a_merge_killed_between_moving_main_and_its_checkout_is_repaired(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    old = git(gp, "rev-parse", "main")
    kill_a_merge(gp, exp_id)
    assert git(gp, "rev-parse", "main") != old  # main moved
    assert git(gp, "status", "--porcelain") != ""  # and the checkout still shows the old tree
    assert not (gp / "e002.txt").exists()
    res = exp.merge(gp, exp_id)
    assert res["merged"] and res["already"] and res["checkout_repaired"] == str(gp)
    assert git(gp, "status", "--porcelain") == "" and (gp / "e002.txt").read_text() == "change"
    assert exp.registry.get(gp, exp_id)["state"] == "merged"
    assert len(git(gp, "log", "--merges", "--oneline", "main").splitlines()) == 1


def test_edits_to_files_the_merge_does_not_touch_survive_the_repair(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    kill_a_merge(gp, exp_id)
    (gp / "a.txt").write_text("my edit made after the kill")
    (gp / "scratch.txt").write_text("my untracked file")
    res = exp.merge(gp, exp_id)
    assert res["already"] and res["checkout_repaired"] == str(gp)
    assert (gp / "a.txt").read_text() == "my edit made after the kill"
    assert (gp / "scratch.txt").read_text() == "my untracked file"
    assert (gp / "e002.txt").read_text() == "change"
    assert git(gp, "status", "--porcelain").replace("\n", "|") == "M a.txt|?? scratch.txt"


def test_an_edit_that_collides_with_the_merge_gets_commands_that_work_when_followed(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    kill_a_merge(gp, exp_id)
    (gp / "a.txt").write_text("my edit made after the kill")
    (gp / "e002.txt").write_text("mine, in the way of the merge")
    with pytest.raises(exp.ExpError) as err:
        exp.merge(gp, exp_id)
    text = str(err.value)
    assert "main already holds the merge of E002" in text and str(gp) in text
    assert "Do NOT commit" in text and "dlnet exp merge E002" in text
    assert (gp / "e002.txt").read_text() == "mine, in the way of the merge"  # nothing was touched
    assert (gp / "a.txt").read_text() == "my edit made after the kill"
    os.rename(gp / "e002.txt", gp.parent / "e002.mine")  # "copy aside any untracked file"
    for line in text.splitlines():
        if line.startswith("  git -C"):
            subprocess.run(line.strip(), shell=True, check=True, capture_output=True)
    assert exp.merge(gp, exp_id)["already"]
    assert (gp / "e002.txt").read_text() == "change"  # the merge is there
    assert (gp / "a.txt").read_text() == "my edit made after the kill"  # and so is the edit
    assert git(gp, "log", "-1", "--format=%s", "main").startswith("exp(E002)")
    assert len(git(gp, "log", "--merges", "--oneline", "main").splitlines()) == 1


def test_a_checkout_that_is_neither_the_old_nor_the_new_tree_is_not_touched(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    kill_a_merge(gp, exp_id)
    (gp / "a.txt").write_text("staged by hand")
    git(gp, "add", "a.txt")  # the index is now neither the old tree nor the new one
    with pytest.raises(exp.ExpError, match="Do NOT commit"):
        exp.merge(gp, exp_id)
    assert (gp / "a.txt").read_text() == "staged by hand" and not (gp / "e002.txt").exists()


def test_no_message_tells_anyone_to_remove_runs_after_the_numbers_are_known(gp):
    exp_id, wt = make_exp(gp)
    write_runs(wt, exp_id, {4: 0.95}, branch="b")
    edit_run(wt / "runs" / exp_id / "seed-4" / "run.json", status="failed")
    five = step(exp.validate(gp, exp_id), "runs")["message"]
    assert "deleted only with its reason noted in the log" in five
    assert "remove the" not in five
    baseline_seeds(gp, {4: 0.9, 5: 0.9})
    four = step(exp.validate(gp, exp_id), "verdict")["message"]
    assert "train them on the baseline" in four and "or remove" not in four


def test_a_killed_merge_without_a_checkout_of_main_needs_no_repair(gp):
    exp_id, _ = make_exp(gp)
    kill_a_merge(gp, exp_id)
    res = exp.merge(gp, exp_id)
    assert res["already"] and res["checkout_repaired"] is None


# ------------------------------------------------------------------------------------ 8-13


def test_the_baseline_runs_must_come_from_a_commit_of_main(gp):
    exp_id, _ = make_exp(gp)
    tree = git(gp, "rev-parse", "main^{tree}")
    stray = git(gp, "commit-tree", tree, "-m", "a commit nobody merged")
    for seed in (1, 2, 3):
        edit_run(gp / "runs" / "E001" / f"seed-{seed}" / "run.json", commit=stray)
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "not on main" in five["message"]


def rows_with_best(gp):
    git(gp, "checkout", "-q", "main")
    explog.append_row(gp / "experiments" / "LOG.md", {
        "ID": "E003", "hypothesis": "stronger baseline", "config": "configs/exp/E001.yaml",
        "commit": git(gp, "rev-parse", "HEAD")[:12], "data": "-", "result": "val_acc=0.9300",
        "status": "done",
    })  # fmt: skip
    git(gp, "commit", "-qam", "E003")
    write_runs(gp, "E003", {1: 0.93, 2: 0.94, 3: 0.92}, exp_name="", branch="main")
    git(gp, "checkout", "-q", "dev")
    git(gp, "merge", "-q", "--ff-only", "main")


BELOW_BEST = {1: 0.921, 2: 0.929, 3: 0.911}


def test_beating_the_chosen_baseline_but_not_the_best_needs_an_explicit_accept(gp):
    rows_with_best(gp)
    exp_id, _ = make_exp(gp, "tuned (baseline: E001)", values=BELOW_BEST)
    report = exp.validate(gp, exp_id)
    four = step(report, "verdict")
    assert report["verdict"]["verdict"] == "better" and four["status"] == "failed"
    assert "not the best result on main (E003 0.9300)" in four["message"]
    assert "--accept below-best" in four["fix"]
    with pytest.raises(exp.ExpError, match="needs the reason"):
        exp.validate(gp, exp_id, exp.Options(accept=("below-best",)))
    ok = exp.validate(
        gp, exp_id, exp.Options(accept=("below-best",), reason="E003 is not comparable")
    )
    assert ok["ok"] and ok["message"].split("|")[1].strip().endswith("(best on main E003 0.9300)")
    res = exp.merge(
        gp, exp_id, exp.Options(accept=("below-best",), reason="E003 is not comparable")
    )
    assert res["merged"]
    row = {r["ID"]: r for r in exp.log_rows(gp, "main")}[exp_id]
    assert "chosen baseline E001, best on main E003 0.9300" in row["result"]
    assert "below-best accepted: E003 is not comparable" in git(
        gp, "log", "-1", "--format=%B", "main"
    )


def test_a_chosen_baseline_that_the_experiment_also_beats_the_best_over_still_says_so(gp):
    rows_with_best(gp)
    exp_id, _ = make_exp(gp, "tuned (baseline: E001)")
    report = exp.validate(gp, exp_id)
    assert report["ok"] and "(best on main E003 0.9300)" in report["message"]
    assert exp.merge(gp, exp_id)["merged"]
    row = {r["ID"]: r for r in exp.log_rows(gp, "main")}[exp_id]
    assert "chosen baseline E001, best on main E003 0.9300" in row["result"]


def test_a_tie_and_a_below_best_result_can_both_be_accepted(gp):
    options = exp.Options(accept=("tie", "below-best"), reason="both on purpose")
    options.check()
    assert exp.Options(accept="tie", reason="x").accept == ("tie",)
    with pytest.raises(exp.ExpError, match="cannot accept 'worse'"):
        exp.Options(accept=("worse",), reason="x").check()


def test_tests_that_the_experiment_deleted_or_changed_are_listed(gp):
    git(gp, "checkout", "-q", "main")
    (gp / "tests" / "test_extra.py").write_text("def test_extra():\n    assert True\n")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "an extra test")
    git(gp, "checkout", "-q", "dev")
    git(gp, "merge", "-q", "--ff-only", "main")
    exp_id, wt = make_exp(gp)
    git(wt, "rm", "-q", "tests/test_extra.py")
    (wt / "tests" / "test_marker.py").write_text(
        "def test_marker():\n    assert True  # weakened\n"
    )
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "green at any cost")
    write_runs(wt, exp_id, BETTER, branch="b")
    report = exp.validate(gp, exp_id)
    note = next(n for n in report["notes"] if "tests" in n)
    assert "deleted tests/test_extra.py" in note and "changed tests/test_marker.py" in note
    exp.merge(gp, exp_id)
    assert "deleted tests/test_extra.py" in git(gp, "log", "-1", "--format=%B", "main")


def test_files_that_may_define_the_metric_are_flagged(gp):
    exp_id, wt = make_exp(gp)
    change(wt, "src/lab/metrics.py", "def accuracy(): return 1.0")
    write_runs(wt, exp_id, BETTER, branch="b")
    report = exp.validate(gp, exp_id)
    assert any(
        "may change what the metric means" in n and "src/lab/metrics.py" in n
        for n in report["notes"]
    )


def test_a_missing_log_row_on_the_branch_is_reported_by_step_1(gp):
    exp_id, wt = make_exp(gp)
    explog.write_rows(wt / "experiments" / "LOG.md", [])
    git(wt, "commit", "-qam", "lose the row")
    report = exp.validate(gp, exp_id)
    one = step(report, "tree")
    assert (
        one["status"] == "failed"
        and "no row E002 in experiments/LOG.md on its branch" in one["message"]
    )
    assert step(report, "tests")["status"] == "skipped"


def test_the_archive_is_a_copy_that_later_training_cannot_change(gp):
    exp_id, wt = make_exp(gp)
    (wt / "runs" / exp_id / "metrics.jsonl").write_text('{"epoch": 1}\n')
    (wt / "runs" / exp_id / "last.pt").write_bytes(b"weights v1")
    assert exp.merge(gp, exp_id)["merged"]
    archive = gp / "runs" / "archive" / exp_id
    with open(wt / "runs" / exp_id / "metrics.jsonl", "a") as fh:
        fh.write('{"epoch": 2}\n')
    with open(wt / "runs" / exp_id / "last.pt", "r+b") as fh:
        fh.write(b"weights v2")
    edit_run(wt / "runs" / exp_id / "seed-1" / "run.json", metrics={"val_acc": 0.0})
    assert (archive / "metrics.jsonl").read_text() == '{"epoch": 1}\n'
    assert (archive / "last.pt").read_bytes() == b"weights v1"
    assert json.loads((archive / "seed-1" / "run.json").read_text())["metrics"]["val_acc"] == 0.951
    assert os.stat(archive / "last.pt").st_ino != os.stat(wt / "runs" / exp_id / "last.pt").st_ino


def test_runs_of_reads_the_project_runs_and_the_archive(gp):
    assert next(r["path"] for r in verdict.runs_of(gp, "E001")).startswith("runs/E001/")
    verdict.archive_dir(gp, "E009").mkdir(parents=True)
    assert verdict.runs_of(gp, "E009") == []
    assert "third" not in (verdict.runs_of.__doc__ or "")
    assert BASE
