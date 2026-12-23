"""The merge gate (dlnet/exp/gate.py, landing.py, verdict.py, mergetree.py): validate, merge, close.
Real git in a temporary folder; the project's own pytest runs in a scratch checkout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from exp_gate_fixtures import TIE, WORSE, git, make_exp, make_project, write_runs

from dlnet import exp
from dlnet.gitops import guard
from dlnet.project import check, explog


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    return make_project(tmp_path)


def steps(report):
    return {s["name"]: s["status"] for s in report["steps"]}


def test_a_better_experiment_passes_every_step_and_validate_changes_nothing(gp):
    exp_id, wt = make_exp(gp)
    before = git(gp, "rev-parse", "main")
    report = exp.validate(gp, exp_id)
    assert report["ok"], report["steps"]
    assert steps(report) == dict.fromkeys(
        ("tree", "tests", "project_check", "verdict", "runs"), "ok"
    )
    assert [s["n"] for s in report["steps"]] == [1, 2, 3, 4, 5]
    assert report["verdict"]["verdict"] == "better" and report["verdict"]["n"] == 3
    assert report["baseline"]["id"] == "E001" and report["baseline"]["source"] == "best_on_main"
    assert report["metric"] == "val_acc" and report["validations"] == 1
    assert report["message"].startswith(
        "exp(E002): wider is better | val_acc 0.9503 vs E001 0.9000"
    )
    assert git(gp, "rev-parse", "main") == before and git(gp, "status", "--porcelain") == ""
    assert git(wt, "status", "--porcelain") == ""
    assert "gate-" not in git(gp, "worktree", "list")
    assert exp.registry.get(gp, exp_id)["state"] == "active"
    assert "every step passes" in exp.render(report)


def test_validate_counts_every_look_and_says_so(gp):
    exp_id, _ = make_exp(gp)
    assert exp.validate(gp, exp_id)["validations"] == 1
    again = exp.validate(gp, exp_id)
    assert again["validations"] == 2
    assert any("validation 2" in n for n in again["notes"])
    assert len(exp.registry.get(gp, exp_id)["validation_log"]) == 2


def test_merge_lands_a_no_ff_commit_with_the_log_row_tag_and_archived_runs(gp):
    exp_id, wt = make_exp(gp)
    old = git(gp, "rev-parse", "main")
    res = exp.merge(gp, exp_id, exp.Options(tag=True))
    assert res["merged"] and res["ok"] and res["sha"] == git(gp, "rev-parse", "main")
    parents = git(gp, "rev-list", "--parents", "-n1", "main").split()[1:]
    assert parents[0] == old and parents[1] == git(wt, "rev-parse", "HEAD")
    subject = git(gp, "log", "-1", "--format=%s", "main")
    assert subject == "exp(E002): wider is better | val_acc 0.9503 vs E001 0.9000 | mlflow:-"
    (row,) = [r for r in exp.log_rows(gp, "main") if r["ID"] == "E002"]
    assert row["status"] == "merged" and row["commit"] == git(wt, "rev-parse", "HEAD")[:12]
    assert "val_acc=0.9503 vs E001 0.9000" in row["result"] and "validated 1x" in row["result"]
    assert git(gp, "rev-parse", "exp/E002") == res["sha"]
    entry = exp.registry.get(gp, exp_id)
    assert entry["state"] == "merged" and entry["merged_sha"] == res["sha"]
    assert (gp / "runs" / "archive" / "E002" / "seed-1" / "run.json").is_file()
    assert (wt / "runs" / "E002" / "seed-1" / "run.json").is_file()  # the worktree is not removed
    assert git(gp, "status", "--porcelain") == ""
    git(gp, "checkout", "-q", "main")
    assert check.check_all(gp)["ok"]  # the project check passes on what landed


def test_a_tie_is_blocked_then_accepted_with_a_reason(gp):
    exp_id, _ = make_exp(gp, values=TIE)
    report = exp.validate(gp, exp_id)
    assert not report["ok"] and steps(report)["verdict"] == "failed"
    assert report["verdict"]["verdict"] == "tie"
    (step,) = [s for s in report["steps"] if s["name"] == "verdict"]
    assert "--accept tie --reason" in step["fix"]
    with pytest.raises(exp.ExpError, match="needs the reason"):
        exp.validate(gp, exp_id, exp.Options(accept="tie"))
    with pytest.raises(exp.ExpError, match="goes with --accept tie"):
        exp.validate(gp, exp_id, exp.Options(reason="x"))
    with pytest.raises(exp.ExpError, match="cannot accept 'worse'"):
        exp.validate(gp, exp_id, exp.Options(accept="worse", reason="x"))
    before = git(gp, "rev-parse", "main")
    refused = exp.merge(gp, exp_id)
    assert refused["merged"] is False and git(gp, "rev-parse", "main") == before
    ok = exp.merge(gp, exp_id, exp.Options(accept="tie", reason="simpler model, same accuracy"))
    assert ok["merged"]
    assert "tie accepted: simpler model, same accuracy" in git(
        gp, "log", "-1", "--format=%B", "main"
    )
    assert "validated 3x" in {r["ID"]: r for r in exp.log_rows(gp, "main")}["E002"]["result"]


def test_worse_and_too_few_seeds_never_pass(gp):
    worse, _ = make_exp(gp, values=WORSE)
    report = exp.validate(gp, worse, exp.Options(accept="tie", reason="why not"))
    assert report["verdict"]["verdict"] == "worse" and not report["ok"]
    few, _ = make_exp(gp, "few seeds", values={1: 0.95, 2: 0.96})
    report = exp.validate(gp, few, exp.Options(accept="tie", reason="why not"))
    assert report["verdict"]["verdict"] == "too_few_seeds" and not report["ok"]
    assert (
        "at least 3 seeds" in next(s for s in report["steps"] if s["name"] == "verdict")["message"]
    )
    assert exp.registry.get(gp, few).get("validations", 0) == 0  # not a statistical look
    assert exp.registry.get(gp, worse)["validations"] == 1
    assert json.dumps(report)  # the report is plain JSON


# ------------------------------------------------------------------------------------ step 1


def step(report, name):
    return next(s for s in report["steps"] if s["name"] == name)


def test_step_1_dirty_tree_open_merge_and_running_processes(gp):
    import subprocess
    import sys

    exp_id, wt = make_exp(gp)
    (wt / "scratch.txt").write_text("x")
    report = exp.validate(gp, exp_id)
    one = step(report, "tree")
    assert one["status"] == "failed" and "uncommitted changes (scratch.txt)" in one["message"]
    assert "nothing" not in one["fix"] and one["fix"]
    assert steps(report)["tests"] == "skipped" and steps(report)["project_check"] == "skipped"
    assert "step 1 failed" in step(report, "tests")["message"]
    assert steps(report)["verdict"] == "ok"  # the other steps still say what they found
    (wt / "scratch.txt").unlink()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=wt)
    try:
        assert "something runs in the worktree" in step(exp.validate(gp, exp_id), "tree")["message"]
    finally:
        proc.kill()
        proc.wait()
    assert exp.validate(gp, exp_id)["ok"]


def test_the_agent_session_that_runs_the_merge_is_not_counted_as_running(gp, monkeypatch):
    import os

    exp_id, _ = make_exp(gp)
    exp.claim_agent(
        gp, exp_id, session="s1", pid=os.getpid()
    )  # this process: an ancestor of itself
    assert exp.validate(gp, exp_id)["ok"]
    import subprocess
    import sys

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        exp.claim_agent(gp, exp_id, session="s2", pid=other.pid)  # alive, not this command's own
        assert f"agent pid {other.pid}" in step(exp.validate(gp, exp_id), "tree")["message"]
    finally:
        other.kill()
        other.wait()


def test_step_1_detached_head_open_merge_missing_folder_and_state(gp, tmp_path):
    import shutil

    exp_id, wt = make_exp(gp)
    git(wt, "checkout", "-q", "--detach")
    assert "detached HEAD" in step(exp.validate(gp, exp_id), "tree")["message"]
    git(wt, "checkout", "-q", exp.registry.get(gp, exp_id)["branch"])
    (wt / "e002.txt").write_text("other")
    git(wt, "commit", "-qam", "again")
    git(gp, "checkout", "-q", "main")
    (gp / "e002.txt").write_text("main side")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "main side")
    git(gp, "checkout", "-q", "dev")
    got = exp.update(gp, exp_id)  # an open merge in the worktree (conflict in e002.txt)
    assert not got["ok"]
    assert "a merge is open" in step(exp.validate(gp, exp_id), "tree")["message"]
    git(wt, "merge", "--abort")
    shutil.rmtree(wt)
    git(gp, "worktree", "prune")
    assert "folder" in step(exp.validate(gp, exp_id), "tree")["message"]
    assert steps(exp.validate(gp, exp_id))["verdict"] == "skipped"
    exp.registry.update(gp, lambda e: e[exp_id].update(state="rejected"))
    assert "is rejected" in step(exp.validate(gp, exp_id), "tree")["message"]


def test_step_1_conflict_with_the_current_main_is_named(gp):
    exp_id, _wt = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    (gp / "e002.txt").write_text("main wrote it first")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "main side")
    git(gp, "checkout", "-q", "dev")
    one = step(exp.validate(gp, exp_id), "tree")
    assert one["status"] == "failed" and "conflict in e002.txt" in one["message"]
    assert one["details"]["conflicts"] == ["e002.txt"]
    assert "dlnet exp update" in one["fix"]


def test_main_moved_between_validate_and_merge_is_judged_again(gp):
    exp_id, _ = make_exp(gp)
    assert exp.validate(gp, exp_id)["ok"]
    git(gp, "checkout", "-q", "main")
    (gp / "e002.txt").write_text("main moved and conflicts")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "main moved")
    git(gp, "checkout", "-q", "dev")
    moved = git(gp, "rev-parse", "main")
    res = exp.merge(gp, exp_id)
    assert res["merged"] is False and "conflict in e002.txt" in step(res, "tree")["message"]
    assert git(gp, "rev-parse", "main") == moved


def test_main_moved_by_someone_else_while_the_gate_ran_is_not_overwritten(gp, monkeypatch):
    exp_id, _ = make_exp(gp)
    real = exp.gate._pytest

    def moves_main(root, tmp, opts):
        new = git(gp, "commit-tree", "main^{tree}", "-p", "main", "-m", "outside")
        git(gp, "update-ref", "refs/heads/main", new)
        return real(root, tmp, opts)

    monkeypatch.setattr(exp.gate, "_pytest", moves_main)
    with pytest.raises(exp.ExpError, match="moved while the gate ran"):
        exp.merge(gp, exp_id)
    assert git(gp, "log", "-1", "--format=%s", "main") == "outside"
    assert exp.registry.get(gp, exp_id)["state"] == "active"


def test_a_checked_out_main_is_updated_and_a_dirty_one_refuses(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    (gp / "mine.txt").write_text("uncommitted")
    git(gp, "add", "mine.txt")
    before = git(gp, "rev-parse", "main")
    res = exp.merge(gp, exp_id)
    assert (
        res["merged"] is False
        and "uncommitted changes or an open merge" in step(res, "tree")["message"]
    )
    assert git(gp, "rev-parse", "main") == before
    git(gp, "reset", "-q", "--hard")
    (gp / "mine.txt").unlink(missing_ok=True)
    res = exp.merge(gp, exp_id)
    assert res["merged"]
    assert (gp / "e002.txt").read_text() == "change"  # the checkout followed
    assert git(gp, "status", "--porcelain") == ""
    assert "E002" in (gp / "experiments" / "LOG.md").read_text()


def test_a_checked_out_main_keeps_untracked_ignored_files(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    (gp / "runs" / "keep.txt").write_text("ignored")
    assert exp.merge(gp, exp_id)["merged"]
    assert (gp / "runs" / "keep.txt").read_text() == "ignored"


# ------------------------------------------------------------------------------------ steps 2, 3


def test_step_2_runs_the_tests_on_the_merged_result_not_on_the_branch(gp):
    exp_id, wt = make_exp(gp)
    (wt / "tests" / "test_a.py").write_text(
        "from pathlib import Path\n\n\ndef test_a():\n    assert Path('a.txt').read_text() == '1'\n"
    )
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "test on a.txt")
    write_runs(wt, exp_id, exp.runs and {1: 0.951, 2: 0.959, 3: 0.941}, branch="b")
    assert exp.validate(gp, exp_id)["ok"]  # passes alone
    git(gp, "checkout", "-q", "main")
    (gp / "a.txt").write_text("2")  # main changes the file, no textual conflict
    git(gp, "commit", "-qam", "a is 2 now")
    git(gp, "checkout", "-q", "dev")
    two = step(exp.validate(gp, exp_id), "tests")
    assert two["status"] == "failed" and "pytest failed on the merged result" in two["message"]
    assert "; FAILED tests/" in two["message"]  # the test is named, not only counted
    assert any("a.txt" in line or "test_a" in line for line in two["details"]["tail"])
    assert steps(exp.validate(gp, exp_id))["tree"] == "ok"
    before = git(gp, "rev-parse", "main")
    assert exp.merge(gp, exp_id)["merged"] is False and git(gp, "rev-parse", "main") == before


def test_step_2_no_tests_means_no_pass(gp):
    exp_id, wt = make_exp(gp)
    git(wt, "rm", "-q", "-r", "tests")
    git(wt, "commit", "-qm", "no tests")
    write_runs(wt, exp_id, {1: 0.951, 2: 0.959, 3: 0.941}, branch="b")
    two = step(exp.validate(gp, exp_id), "tests")
    assert two["status"] == "failed" and "no tests" in two["message"]


def test_step_2_timeout_and_a_missing_python(gp):
    exp_id, wt = make_exp(gp)
    (wt / "tests" / "test_slow.py").write_text(
        "import time\n\n\ndef test_s():\n    time.sleep(30)\n"
    )
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "slow")
    write_runs(wt, exp_id, {1: 0.951, 2: 0.959, 3: 0.941}, branch="b")
    two = step(exp.validate(gp, exp_id, exp.Options(test_timeout=2)), "tests")
    assert two["status"] == "failed" and "did not finish in 2 s" in two["message"]
    two = step(exp.validate(gp, exp_id, exp.Options(python="/nonexistent/python")), "tests")
    assert "could not be started" in two["message"]


def test_step_3_a_script_that_wrote_to_the_shared_data_is_caught(gp):
    exp_id, wt = make_exp(gp)
    assert (wt / "data" / "d.csv").is_symlink()
    (wt / "data" / "d.csv").write_text("x,y\n9,9\n")  # writes through the link: main's file changes
    three = step(exp.validate(gp, exp_id), "project_check")
    assert three["status"] == "failed" and "data_hash_mismatch" in three["message"]
    (gp / "data" / "d.csv").write_text("x,y\n1,2\n")


def test_step_3_a_real_data_file_a_foreign_link_and_a_changed_manifest(gp, tmp_path):
    import os

    exp_id, wt = make_exp(gp)
    (wt / "data" / "d.csv").unlink()
    (wt / "data" / "d.csv").write_text("x,y\n1,2\n")  # same content, but not main's file
    three = step(exp.validate(gp, exp_id), "project_check")
    assert "data/d.csv is a real file in the experiment" in three["message"]
    (wt / "data" / "d.csv").unlink()
    elsewhere = tmp_path / "elsewhere.csv"
    elsewhere.write_text("x,y\n1,2\n")
    os.symlink(elsewhere, wt / "data" / "d.csv")
    assert (
        "points outside the project's data/"
        in step(exp.validate(gp, exp_id), "project_check")["message"]
    )
    (wt / "data" / "d.csv").unlink()
    os.symlink((gp / "data" / "d.csv").resolve(), wt / "data" / "d.csv")
    (wt / "data" / "notes").mkdir()
    (wt / "data" / "notes" / ".keep").write_text("")  # dotfiles and README are not data
    assert exp.validate(gp, exp_id)["ok"]
    (wt / "splits" / "splits.json").write_text(
        '{"seed": 9, "fractions": {"train": 0.7, "val": 0.15, "test": 0.15}, "indices": null}\n'
    )
    git(wt, "commit", "-qam", "new split")
    write_runs(wt, exp_id, {1: 0.951, 2: 0.959, 3: 0.941}, branch="b", split="x" * 64)
    three = step(exp.validate(gp, exp_id), "project_check")
    assert "changes splits/splits.json" in three["message"]


def test_step_3_the_project_check_errors_are_listed(gp):
    exp_id, wt = make_exp(gp)
    (wt / "requirements.lock").unlink()
    git(wt, "commit", "-qam", "drop the lock")
    write_runs(wt, exp_id, {1: 0.951, 2: 0.959, 3: 0.941}, branch="b")
    three = step(exp.validate(gp, exp_id), "project_check")
    assert three["status"] == "failed" and "lock_missing" in three["message"]


# ------------------------------------------------------------------------------------ steps 4, 5


def test_step_5_a_run_from_a_dirty_commit_blocks(gp):
    exp_id, _wt = make_exp(gp, dirty=True)
    five = step(exp.validate(gp, exp_id), "runs")
    assert five["status"] == "failed" and "trained from a dirty tree" in five["message"]
    assert len(five["details"]["problems"]) == 3
    assert exp.merge(gp, exp_id)["merged"] is False


def test_step_5_commit_not_on_the_branch_foreign_experiment_and_unfinished_run(gp):
    exp_id, wt = make_exp(gp)
    other = git(gp, "rev-parse", "main")
    write_runs(
        wt, exp_id, {1: 0.951}, commit=other[:-1] + ("0" if other[-1] != "0" else "1"), branch="b"
    )
    write_runs(wt, exp_id, {2: 0.959}, exp_name="E999", branch="b")
    write_runs(wt, exp_id, {3: 0.941}, status="running", branch="b")
    five = step(exp.validate(gp, exp_id), "runs")
    text = " ".join(p["problem"] for p in five["details"]["problems"])
    assert "is not on the experiment branch" in text and "not in E002" in text
    assert "not 'done'" in text


def test_step_5_data_split_and_epochs_must_match_the_baseline(gp):
    exp_id, _wt = make_exp(gp, data="f" * 64, epochs=9, split="e" * 64)
    five = step(exp.validate(gp, exp_id), "runs")
    text = " ".join(p["problem"] for p in five["details"]["problems"])
    for what in ("data version", "epochs", "split"):
        assert f"the {what} of E002 differs from the baseline's" in text


def test_step_5_runs_that_do_not_record_what_they_ran_on(gp):
    exp_id, wt = make_exp(gp)
    for file in (wt / "runs" / exp_id).rglob("run.json"):
        info = json.loads(file.read_text())
        info.pop("epochs")
        info["data"] = ""
        file.write_text(json.dumps(info))
    # one experiment run says epochs 7: the group disagrees with itself too
    for seed, epochs in ((1, 7), (2, 8)):
        file = wt / "runs" / exp_id / f"seed-{seed}" / "run.json"
        info = json.loads(file.read_text())
        info["epochs"] = epochs
        file.write_text(json.dumps(info))
    text = " ".join(
        p["problem"] for p in step(exp.validate(gp, exp_id), "runs")["details"]["problems"]
    )
    assert "does not record its data version" in text and "runs disagree on the epochs" in text


def test_step_5_no_runs_at_all(gp):
    got = exp.start(gp, "nothing trained")
    report = exp.validate(gp, got["id"])
    assert "has no runs" in step(report, "runs")["message"]
    assert step(report, "verdict")["status"] == "failed"
    assert report["message"] is None and report["verdict"] is None
    assert "no validation metric" in step(report, "verdict")["message"]


def test_step_5_a_baseline_run_from_a_dirty_tree_and_duplicate_seeds(gp):
    exp_id, wt = make_exp(gp)
    run = gp / "runs" / "E001" / "seed-1" / "run.json"
    info = json.loads(run.read_text())
    info["dirty"] = True
    run.write_text(json.dumps(info))
    assert (
        "baseline run trained from a dirty tree"
        in step(exp.validate(gp, exp_id), "runs")["message"]
    )
    info["dirty"] = False
    run.write_text(json.dumps(info))
    write_runs(
        wt, exp_id, {1: 0.99}, branch="b"
    )  # a second run with seed 1 in seed-1/... same file
    twin = wt / "runs" / exp_id / "twin"
    twin.mkdir()
    (twin / "run.json").write_text((wt / "runs" / exp_id / "seed-1" / "run.json").read_text())
    assert "appears twice" in step(exp.validate(gp, exp_id), "runs")["message"]


def test_verdict_the_baseline_from_the_log_and_from_the_flag(gp):
    git(gp, "checkout", "-q", "main")
    # a second finished baseline that is better than E001
    explog.append_row(gp / "experiments" / "LOG.md", {
        "ID": "E003", "hypothesis": "stronger baseline", "config": "configs/exp/E001.yaml",
        "commit": git(gp, "rev-parse", "HEAD")[:12], "data": "-", "result": "val_acc=0.9300",
        "status": "done",
    })  # fmt: skip
    git(gp, "commit", "-qam", "E003")
    write_runs(gp, "E003", {1: 0.93, 2: 0.94, 3: 0.92}, exp_name="", branch="main")
    git(gp, "checkout", "-q", "dev")
    git(gp, "merge", "-q", "--ff-only", "main")
    exp_id, _ = make_exp(gp, "tuned (baseline: E001)")
    report = exp.validate(gp, exp_id)
    assert report["baseline"]["id"] == "E001" and report["baseline"]["source"] == "declared"
    assert report["baseline"]["best_id"] == "E003"
    assert any(
        "not the best result on main" in n or "does not" in n or "best result on main is E003" in n
        for n in report["notes"]
    )
    explicit = exp.validate(gp, exp_id, exp.Options(baseline="E003"))
    assert explicit["baseline"]["source"] == "explicit"
    assert explicit["verdict"]["verdict"] == "better"
    best = exp.validate(gp, make_exp(gp, "plain")[0])
    assert best["baseline"]["id"] == "E003" and best["baseline"]["source"] == "best_on_main"
    for bad, why in (("E404", "not a finished experiment of main"), (exp_id, "its own baseline")):
        step4 = step(exp.validate(gp, exp_id, exp.Options(baseline=bad)), "verdict")
        assert step4["status"] == "failed" and why in step4["message"]


def test_verdict_with_no_baseline_on_main_fails_with_the_way_out(gp):
    git(gp, "checkout", "-q", "main")
    (gp / "experiments" / "LOG.md").write_text(
        (gp / "experiments" / "LOG.md").read_text().replace("| done |", "| failed |")
    )
    git(gp, "commit", "-qam", "nothing finished")
    git(gp, "checkout", "-q", "dev")
    git(gp, "merge", "-q", "--ff-only", "main")
    exp_id, _ = make_exp(gp)
    four = step(exp.validate(gp, exp_id), "verdict")
    assert "no baseline" in four["message"] and four["fix"]
    assert step(exp.validate(gp, exp_id), "runs")["status"] == "failed"


def test_test_metrics_never_decide(gp):
    exp_id, _ = make_exp(gp)
    four = step(exp.validate(gp, exp_id, exp.Options(metric="test_acc")), "verdict")
    assert four["status"] == "failed" and "never used to decide" in four["message"]
    report = exp.validate(gp, exp_id)
    assert report["verdict"]["test"]["test_acc"] == {
        "exp": pytest.approx(0.9),
        "baseline": pytest.approx(0.9),
    }


def test_a_metric_where_lower_is_better_and_the_project_setting(gp):
    exp_id, wt = make_exp(gp)
    for tree in (gp / "runs" / "E001", wt / "runs" / exp_id):
        for file in tree.rglob("run.json"):
            info = json.loads(file.read_text())
            info["metrics"] = {"val_loss": 1 - info["metrics"]["val_acc"]}
            file.write_text(json.dumps(info))
    report = exp.validate(gp, exp_id, exp.Options(metric="val_loss"))
    assert report["mode"] == "min" and report["verdict"]["verdict"] == "better"
    # the main log only has val_acc rows: val_loss comes from the runs of E001
    assert (
        exp.validate(gp, exp_id, exp.Options(metric="val_loss", mode="max"))["verdict"]["verdict"]
        == "worse"
    )
    bad = step(exp.validate(gp, exp_id, exp.Options(metric="val_loss", mode="sideways")), "verdict")
    assert "bad metric mode" in bad["message"]
    from dlnet.gitops import project as gproject

    gproject.update_config(gp, {"metric": "val_loss", "metric_mode": "min"})
    assert exp.validate(gp, exp_id)["metric"] == "val_loss"


def test_a_baseline_with_too_few_runs_is_named(gp):
    exp_id, _ = make_exp(gp)
    (gp / "runs" / "E001" / "seed-3" / "run.json").unlink()
    four = step(exp.validate(gp, exp_id), "verdict")
    assert four["status"] == "failed" and "baseline [1, 2]" in four["message"]
    # the log row alone ranks a baseline whose runs are gone, and then it has no seeds
    import shutil

    shutil.rmtree(gp / "runs" / "E001")
    assert "baseline []" in step(exp.validate(gp, exp_id), "verdict")["message"]


def test_the_runs_of_a_merged_baseline_are_found_in_the_archive(gp):
    first, _ = make_exp(gp)
    assert exp.merge(gp, first)["merged"]
    second, _wt = make_exp(gp, "next (baseline: E002)", values={1: 0.99, 2: 0.98, 3: 0.97})
    report = exp.validate(gp, second)
    assert report["baseline"]["id"] == "E002" and report["verdict"]["n"] == 3
    assert report["baseline"]["best_id"] == "E002"


# ------------------------------------------------------------------------------------ all or nothing


def scratch_left(gp):
    tmp = gp / ".dlnet" / "tmp"
    return [p.name for p in tmp.iterdir()] if tmp.is_dir() else []


def test_a_late_failure_leaves_main_exactly_as_it_was_checked_out(gp, monkeypatch):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    before = git(gp, "rev-parse", "main")
    tree = git(gp, "ls-files", "-s")

    def boom(folder, old, new):
        raise exp.ExpError("the checkout refused the update")

    monkeypatch.setattr(exp.mergetree, "sync_checkout", boom)
    with pytest.raises(exp.ExpError, match="checkout refused"):
        exp.merge(gp, exp_id, exp.Options(tag=True))
    assert git(gp, "rev-parse", "main") == before and git(gp, "ls-files", "-s") == tree
    assert git(gp, "status", "--porcelain") == "" and git(gp, "tag", "-l") == ""
    assert not (gp / "runs" / "archive" / exp_id).exists() and scratch_left(gp) == []
    assert exp.registry.get(gp, exp_id)["state"] == "active"


def fail_when_state_becomes_merged(monkeypatch, exp_id):
    real = exp.registry.update

    def fails_on_state(root, change, **kw):
        probe = {exp_id: {}}
        try:
            change(probe)
        except KeyError:
            return real(root, change, **kw)
        if probe[exp_id].get("state") == "merged":
            raise OSError("disk full while writing the registry")
        return real(root, change, **kw)

    monkeypatch.setattr(exp.registry, "update", fails_on_state)


def test_a_failure_after_main_moved_puts_it_back(gp, monkeypatch):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    before = git(gp, "rev-parse", "main")
    fail_when_state_becomes_merged(monkeypatch, exp_id)
    with pytest.raises(OSError, match="disk full"):
        exp.merge(gp, exp_id, exp.Options(tag=True))
    assert git(gp, "rev-parse", "main") == before and git(gp, "status", "--porcelain") == ""
    assert git(gp, "tag", "-l") == "" and not (gp / "e002.txt").exists()
    assert not (gp / "runs" / "archive" / exp_id).exists()


def test_a_crash_in_the_middle_of_the_gate_changes_nothing_and_frees_the_lock(gp, monkeypatch):
    exp_id, _ = make_exp(gp)
    before = git(gp, "rev-parse", "main")

    def crash(root, tmp, opts):
        raise KeyboardInterrupt

    monkeypatch.setattr(exp.gate, "_pytest", crash)
    with pytest.raises(KeyboardInterrupt):
        exp.merge(gp, exp_id)
    assert git(gp, "rev-parse", "main") == before and scratch_left(gp) == []
    assert "gate-" not in git(gp, "worktree", "list")
    with exp.main_lock(gp, "next", timeout=0.2):  # the lock died with the failed merge
        pass
    monkeypatch.undo()
    assert exp.merge(gp, exp_id)["merged"]


def test_a_merge_that_landed_but_never_reached_the_registry_is_finished_by_the_next_call(
    gp, monkeypatch
):
    exp_id, _ = make_exp(gp)
    monkeypatch.setattr(exp.mergetree, "put_back", lambda *a: None)  # a kill cannot roll back
    fail_when_state_becomes_merged(monkeypatch, exp_id)
    with pytest.raises(OSError):
        exp.merge(gp, exp_id)
    monkeypatch.undo()
    assert exp.registry.get(gp, exp_id)["state"] == "active"  # main moved, the registry did not
    again = exp.merge(gp, exp_id)
    assert again["merged"] and again["already"]
    assert exp.registry.get(gp, exp_id)["state"] == "merged"
    assert len(git(gp, "log", "--merges", "--oneline", "main").splitlines()) == 1


def test_two_merges_at_the_same_time_are_serialized_by_the_lock(gp):
    import threading

    a, _ = make_exp(gp, "first (baseline: E001)")
    b, _ = make_exp(gp, "second (baseline: E001)", values={1: 0.955, 2: 0.957, 3: 0.945})
    results: dict[str, object] = {}

    def run(exp_id):
        try:
            # whichever lands second beats E001 but not the one that landed first
            both = exp.Options(accept=("below-best",), reason="parallel experiments")
            results[exp_id] = exp.merge(gp, exp_id, both)["merged"]
        except exp.ExpError as exc:  # pragma: no cover - the test fails below
            results[exp_id] = exc

    threads = [threading.Thread(target=run, args=(i,)) for i in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(180)
    assert results == {a: True, b: True}, results
    merges = git(gp, "log", "--merges", "--format=%s", "main").splitlines()
    assert len(merges) == 2 and all(m.startswith("exp(E00") for m in merges)
    rows = {r["ID"]: r["status"] for r in exp.log_rows(gp, "main")}
    assert rows == {"E001": "done", "E002": "merged", "E003": "merged"}


def test_a_merge_waits_for_the_lock_and_gives_up_with_the_holder(gp):
    exp_id, _ = make_exp(gp)
    with (
        exp.main_lock(gp, "merge E999"),
        pytest.raises(exp.ExpError, match=r"main is busy.*merge E999"),
    ):
        exp.merge(gp, exp_id, lock_timeout=0.2)
    assert git(gp, "log", "--merges", "main").strip() == ""


def test_parallel_experiments_merge_one_after_the_other_without_a_log_conflict(gp):
    a, _wt_a = make_exp(gp, "first (baseline: E001)")
    b, wt_b = make_exp(gp, "second (baseline: E001)", values={1: 0.955, 2: 0.957, 3: 0.945})
    assert exp.merge(gp, a)["merged"]
    # E003 was started before E002 landed: its log differs from main's in a neighbouring line
    assert git(wt_b, "diff", "--stat", "main", "--", "experiments/LOG.md")
    res = exp.merge(gp, b)
    assert res["merged"], res["steps"]
    rows = {r["ID"]: r for r in exp.log_rows(gp, "main")}
    assert rows["E002"]["status"] == rows["E003"]["status"] == "merged"
    assert rows["E001"]["status"] == "done"
    git(gp, "checkout", "-q", "main")
    assert check.check_all(gp)["ok"]


def test_the_same_id_changed_on_both_sides_stays_a_conflict(gp):
    a, wt = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    log = gp / "experiments" / "LOG.md"
    log.write_text(log.read_text() + "| E002 | stolen id | - | - | - | - | - | planned |\n")
    git(gp, "commit", "-qam", "someone logs E002 on main")
    git(gp, "checkout", "-q", "dev")
    before = git(gp, "rev-parse", "main")
    res = exp.merge(gp, a)
    one = step(res, "tree")
    assert not res["merged"] and "both sides changed the same log row(s): E002" in one["message"]
    assert one["details"]["conflicts"] == ["experiments/LOG.md"]
    assert git(gp, "rev-parse", "main") == before
    assert exp.update(gp, a)["ok"] is False  # exp update leaves it too
    assert exp.status(gp, a)["conflicts"] == ["experiments/LOG.md"]
    assert "<<<<<<<" in (wt / "experiments" / "LOG.md").read_text()


def test_exp_update_merges_the_log_by_row(gp):
    a, _ = make_exp(gp, "first (baseline: E001)")
    b, wt_b = make_exp(gp, "second (baseline: E001)")
    assert exp.merge(gp, a)["merged"]
    res = exp.update(gp, b)
    assert res["ok"] and res["log_union"] and res["merged"] and not res["merging"]
    rows = {r["ID"]: r["status"] for r in explog.read_rows(wt_b / "experiments" / "LOG.md")}
    assert rows["E002"] == "merged" and rows["E003"] == "planned"
    assert git(wt_b, "status", "--porcelain") == ""
    again = exp.update(gp, b)
    assert again["ok"] and not again["merged"] and not again["log_union"]


def test_exp_update_resolves_only_the_log_when_other_files_conflict(gp):
    a, _ = make_exp(gp, "first (baseline: E001)")
    b, wt_b = make_exp(gp, "second (baseline: E001)")
    (wt_b / "e002.txt").write_text("b's version")  # E002's own file: will conflict with main's
    git(wt_b, "add", "-A")
    git(wt_b, "commit", "-qm", "b edits e002.txt")
    assert exp.merge(gp, a)["merged"]
    res = exp.update(gp, b)
    assert not res["ok"] and res["conflicts"] == ["e002.txt"] and res["log_union"]
    assert "E002 | " in (wt_b / "experiments" / "LOG.md").read_text()
    assert "<<<<<<<" not in (wt_b / "experiments" / "LOG.md").read_text()


# ------------------------------------------------------------------------------------ close


def test_close_records_a_rejected_experiment_on_main_and_keeps_the_branch_and_runs(gp):
    exp_id, wt = make_exp(gp, values=WORSE)
    entry = exp.registry.get(gp, exp_id)
    exp.validate(gp, exp_id)  # a look is counted
    before = git(gp, "rev-parse", "main")
    res = exp.close(gp, exp_id, "no gain over the baseline")
    assert res["state"] == "rejected" and res["logged"] and res["worktree_removed"]
    assert res["branch"] == "dlnet/archive/E002" and res["runs"] == 3
    assert not wt.exists() and "E002" not in git(gp, "worktree", "list")
    assert git(gp, "rev-parse", "dlnet/archive/E002") and not git(
        gp, "branch", "--list", entry["branch"]
    )
    assert (gp / "runs" / "archive" / "E002" / "seed-2" / "run.json").is_file()
    (row,) = [r for r in exp.log_rows(gp, "main") if r["ID"] == "E002"]
    assert (
        row["status"] == "rejected"
        and row["commit"] == git(gp, "rev-parse", "dlnet/archive/E002")[:12]
    )
    assert (
        "val_acc=0.8000" in row["result"] and "rejected: no gain over the baseline" in row["result"]
    )
    assert "validated 1x" in row["result"] and "n=3 runs" in row["result"]
    assert git(gp, "rev-parse", "main") != before
    assert git(gp, "diff", "--name-only", before, "main").splitlines() == [
        "configs/exp/E002.yaml",
        "experiments/LOG.md",
    ]
    assert "log-only commit" in git(gp, "log", "-1", "--format=%B", "main")
    assert exp.registry.get(gp, exp_id)["state"] == "rejected"
    git(gp, "checkout", "-q", "main")
    assert check.check_all(gp)["ok"]
    assert (
        "gone" in exp.list_experiments(gp)[0]["state"]
        or exp.list_experiments(gp)[0]["exists"] is False
    )
    again = exp.close(gp, exp_id, "no gain over the baseline")  # safe to repeat
    assert again["logged"] is False and again["state"] == "rejected"


def test_close_delete_branch_and_discard_runs_are_explicit(gp):
    exp_id, _wt = make_exp(gp)
    res = exp.close(gp, exp_id, "dead end", delete_branch=True, discard_runs=True)
    assert res["branch"] is None and res["archived_runs"] is None
    assert git(gp, "branch", "--list", "dlnet/*") == "" and not (gp / "runs" / "archive").exists()
    again = exp.close(gp, exp_id, "dead end", delete_branch=True)  # repeating finds nothing left
    assert again["branch"] is None and again["logged"] is False


def test_close_needs_a_reason_and_refuses_what_would_lose_work(gp):
    import subprocess
    import sys

    exp_id, wt = make_exp(gp)
    with pytest.raises(exp.ExpError, match="needs a reason"):
        exp.close(gp, exp_id, "  ")
    (wt / "notes.txt").write_text("unsaved idea")
    with pytest.raises(
        exp.ExpError, match=r"uncommitted work in .*E002.*notes\.txt.*--discard-uncommitted"
    ):
        exp.close(gp, exp_id, "no")
    assert wt.exists() and "E002" not in {r["ID"]: 1 for r in exp.log_rows(gp, "main")}
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=wt)
    try:
        with pytest.raises(exp.ExpError, match=rf"something runs in .*pid {proc.pid}"):
            exp.close(gp, exp_id, "no", discard_uncommitted=True)
    finally:
        proc.kill()
        proc.wait()
    assert wt.exists()
    res = exp.close(gp, exp_id, "no", discard_uncommitted=True)
    assert res["worktree_removed"] and not wt.exists()


def test_close_refuses_an_open_merge_a_taken_archive_branch_and_a_dirty_main(gp):
    exp_id, wt = make_exp(gp)
    git(gp, "branch", "dlnet/archive/E002")
    with pytest.raises(exp.ExpError, match="dlnet/archive/E002 exists already"):
        exp.close(gp, exp_id, "no")
    git(gp, "branch", "-D", "dlnet/archive/E002")
    git(gp, "checkout", "-q", "main")
    (gp / "x.txt").write_text("wip")
    git(gp, "add", "x.txt")
    with pytest.raises(exp.ExpError, match="checked out in .* with uncommitted changes"):
        exp.close(gp, exp_id, "no")
    git(gp, "reset", "-q", "--hard")
    assert git(gp, "rev-parse", "main") == exp.registry.get(gp, exp_id)["base_sha"]
    assert wt.exists()


def test_close_updates_a_checked_out_main(gp):
    exp_id, _ = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    assert exp.close(gp, exp_id, "no")["logged"]
    assert "rejected" in (gp / "experiments" / "LOG.md").read_text()
    assert (gp / "configs" / "exp" / "E002.yaml").is_file() and git(
        gp, "status", "--porcelain"
    ) == ""


def test_close_after_a_merge_only_cleans_up(gp):
    exp_id, wt = make_exp(gp)
    assert exp.merge(gp, exp_id)["merged"]
    res = exp.close(gp, exp_id)  # no reason needed, no log change
    assert res["state"] == "merged" and res["logged"] is False and not wt.exists()
    assert {r["ID"]: r["status"] for r in exp.log_rows(gp, "main")}["E002"] == "merged"
    assert res["branch"] == "dlnet/archive/E002"


def test_close_will_not_reject_what_is_merged_on_main(gp):
    exp_id, _ = make_exp(gp)
    assert exp.merge(gp, exp_id)["merged"]
    exp.registry.update(gp, lambda e: e[exp_id].update(state="active"))
    with pytest.raises(exp.ExpError, match="is merged on main"):
        exp.close(gp, exp_id, "oops")


def test_close_without_runs_a_folder_or_a_branch(gp):
    got = exp.start(gp, "nothing happened")
    res = exp.close(gp, got["id"], "abandoned before training")
    assert res["runs"] == 0 and res["archived_runs"] is None and res["logged"]
    (row,) = [r for r in exp.log_rows(gp, "main") if r["ID"] == "E002"]
    assert "no finished runs" in row["result"]
    again = exp.start(gp, "gone folder")
    import shutil

    shutil.rmtree(again["abs_path"])
    git(gp, "worktree", "prune")
    assert exp.close(gp, again["id"], "lost the folder")["state"] == "rejected"
    broken = exp.start(gp, "gone branch")
    git(gp, "worktree", "remove", "--force", broken["abs_path"])
    git(gp, "branch", "-D", broken["branch"])
    with pytest.raises(exp.ExpError, match="is gone: nothing to record"):
        exp.close(gp, broken["id"], "no branch")


# ------------------------------------------------------------------------------------ CLI


def run_cli(capsys, *argv: str, code: int = 0):
    from dlnet import cli

    assert cli.main(list(argv)) == code
    return capsys.readouterr()


def test_cli_validate_json_and_text_exit_codes(gp, capsys):
    exp_id, _ = make_exp(gp)
    out = run_cli(capsys, "exp", "validate", exp_id, "--repo", str(gp), "--json").out
    report = json.loads(out)
    assert report["ok"] and [s["status"] for s in report["steps"]] == ["ok"] * 5
    text = run_cli(capsys, "exp", "validate", exp_id, "--repo", str(gp), "--metric", "val_acc").out
    assert "every step passes" in text and "1 tree" in text and "5 runs" in text
    tie, _ = make_exp(gp, "tie", values=TIE)
    text = run_cli(capsys, "exp", "validate", tie, "--repo", str(gp), code=1).out
    assert "FAILED" in text and "-> a tie is not a result" in text
    run_cli(capsys, "exp", "validate", tie, "--repo", str(gp), "--accept", "tie", "--reason",
            "same accuracy, fewer parameters")  # fmt: skip


def test_cli_merge_and_close_and_their_refusals(gp, capsys):
    from dlnet.cli_util import CliError

    good, _ = make_exp(gp)
    bad, _ = make_exp(gp, "worse", values=WORSE)
    text = run_cli(capsys, "exp", "merge", bad, "--repo", str(gp), code=1).out
    assert "nothing was merged; main is unchanged" in text
    text = run_cli(capsys, "exp", "merge", good, "--repo", str(gp), "--tag").out
    assert "E002: merged into main as " in text
    res = json.loads(run_cli(capsys, "exp", "merge", good, "--repo", str(gp), "--json", code=1).out)
    assert (
        res["merged"] is False
        and "only an active experiment is merged" in res["steps"][0]["message"]
    )
    text = run_cli(capsys, "exp", "close", bad, "--repo", str(gp), "--reason", "worse").out
    assert (
        "E003: rejected (log commit on main)" in text
        and "branch kept as dlnet/archive/E003" in text
    )
    assert "runs copied to" in text
    with pytest.raises(CliError, match="needs the experiment ID"):
        run_cli(capsys, "exp", "close", "--repo", str(gp))
    fresh = exp.start(gp, "fresh")["id"]
    with pytest.raises(CliError, match="needs a reason"):
        run_cli(capsys, "exp", "close", fresh, "--repo", str(gp))
    status = run_cli(capsys, "exp", "list", "--repo", str(gp)).out
    assert "merged" in status and "gone" in status


def test_the_merge_says_when_it_only_finished_the_bookkeeping(gp, capsys, monkeypatch):
    exp_id, _ = make_exp(gp)
    monkeypatch.setattr(exp.mergetree, "put_back", lambda *a: None)
    fail_when_state_becomes_merged(monkeypatch, exp_id)
    with pytest.raises(OSError):
        exp.merge(gp, exp_id)
    monkeypatch.undo()
    assert (
        "bookkeeping of an earlier merge"
        in run_cli(capsys, "exp", "merge", exp_id, "--repo", str(gp)).out
    )


def test_report_shape_is_what_a_report_looks_like(gp):
    exp_id, _ = make_exp(gp)
    shape, real = exp.report_shape(), exp.validate(gp, exp_id)
    assert set(shape) == set(real)
    assert set(shape["steps"][0]) == set(real["steps"][0])
    assert set(shape["verdict"]) <= set(real["verdict"])
    assert set(shape["baseline"]) == set(real["baseline"])


# ------------------------------------------------------------------------------------ verdict


def run_dict(number, value, **kw):
    base = {"path": f"runs/x/{number}", "id": "E9", "commit": "c", "dirty": False, "seed": number,
            "status": "done", "metrics": {"val_acc": value}, "exp": "E9", "branch": "",
            "data": "d", "epochs": 5, "split_sha256": "s"}  # fmt: skip
    return {**base, **kw}


def test_decide_pairs_seeds_and_needs_three_in_common():
    from dlnet.exp import verdict

    mine = [run_dict(s, v) for s, v in ((1, 0.95), (2, 0.96), (3, 0.94))]
    base = [run_dict(s, v) for s, v in ((4, 0.90), (5, 0.91), (6, 0.89))]
    out = verdict.decide(mine, base, "val_acc", "max")
    assert out["verdict"] == "seeds_differ" and out["n"] == 0 and "same seeds" in out["reason"]
    assert out["mean_exp"] is None and out["delta"] is None
    base = [run_dict(s, v) for s, v in ((1, 0.90), (2, 0.91), (3, 0.89))]
    assert verdict.decide(mine, base, "val_acc", "max")["verdict"] in ("tie", "better")
    assert verdict.decide(mine, [], "val_acc", "max")["delta"] is None
    nan = [run_dict(1, float("nan")), run_dict(2, 0.9, seed=None)]
    out = verdict.decide(nan, base, "val_acc", "max")
    assert out["verdict"] == "too_few_seeds"
    ties = [run_dict(s, v) for s, v in ((1, 0.90), (2, 0.91), (3, 0.89))]
    assert verdict.decide(ties, base, "val_acc", "max")["reason"] == (
        "the paired test cannot be computed (identical differences)"
    )


def test_a_constant_gain_is_not_proof_but_a_constant_loss_is_a_loss():
    from dlnet.exp import verdict

    base = [run_dict(s, v) for s, v in ((1, 0.90), (2, 0.91), (3, 0.89))]
    up = [run_dict(s, v + 0.05) for s, v in ((1, 0.90), (2, 0.91), (3, 0.89))]
    down = [run_dict(s, v - 0.05) for s, v in ((1, 0.90), (2, 0.91), (3, 0.89))]
    assert verdict.decide(up, base, "val_acc", "max")["verdict"] == "tie"
    assert verdict.decide(down, base, "val_acc", "max")["verdict"] == "worse"
    assert (
        verdict.decide(down, base, "val_acc", "min")["verdict"] == "tie"
    )  # lower is better: a gain


def test_a_gain_inside_the_seed_noise_is_a_tie():
    from dlnet.exp import verdict

    base = [run_dict(s, v) for s, v in ((1, 0.50), (2, 0.90), (3, 0.70))]
    mine = [run_dict(s, v) for s, v in ((1, 0.51), (2, 0.915), (3, 0.711))]
    out = verdict.decide(mine, base, "val_acc", "max")
    assert (
        out["verdict"] == "tie"
        and out["words"] == "better"
        and "within the seed noise" in out["reason"]
    )


def test_pick_metric_defaults(gp):
    from dlnet.exp import verdict

    runs = [run_dict(1, 0.9, metrics={"val_loss": 0.1, "val_acc": 0.9, "test_acc": 1})]
    assert verdict.pick_metric(gp, runs) == ("val_acc", "max")
    assert verdict.pick_metric(gp, runs, "val_loss") == ("val_loss", "min")
    with pytest.raises(exp.ExpError, match="no validation metric"):
        verdict.pick_metric(gp, [run_dict(1, 0.9, metrics={"test_acc": 1})])
    with pytest.raises(exp.ExpError, match="no validation metric"):
        verdict.pick_metric(gp, [])
    assert verdict.score(gp, {"ID": "E404", "result": "val_acc=oops"}, "val_acc") is None
    assert verdict.score(gp, {"ID": "E404", "result": "other=1"}, "val_acc") is None
    assert verdict.declared_baseline("try it, Baseline = e007") == "E007"
    assert verdict.declared_baseline("no mention") is None
