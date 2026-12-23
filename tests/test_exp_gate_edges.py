"""Edge cases of the merge gate that keep its code at 100%: missing branches and folders, git
plumbing failures, an unusual log, an identity-less repository, rollbacks without a checkout."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from exp_gate_fixtures import git, make_exp, make_project

from dlnet import cli, exp
from dlnet.exp import landing, mergetree, verdict
from dlnet.gitops import guard
from dlnet.gitops import project as gproject
from dlnet.project import explog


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


def test_a_missing_target_branch_and_a_missing_experiment_branch(gp):
    exp_id, _wt = make_exp(gp)
    gproject.update_config(gp, {"default_branch": "ghost"})
    msg = step(exp.validate(gp, exp_id), "tree")["message"]
    assert "the branch 'ghost' does not exist" in msg
    gproject.update_config(gp, {"default_branch": "main"})
    branch = exp.registry.get(gp, exp_id)["branch"]
    git(gp, "update-ref", "-d", f"refs/heads/{branch}")
    report = exp.validate(gp, exp_id)
    assert f"the branch {branch} is gone" in step(report, "tree")["message"]
    assert step(report, "verdict")["status"] == "skipped"


def test_nothing_to_merge_and_an_existing_tag(gp):
    exp_id, wt = make_exp(gp)
    git(gp, "tag", "exp/E002", "main")
    msg = step(exp.validate(gp, exp_id, exp.Options(tag=True)), "tree")["message"]
    assert "the tag exp/E002 exists already" in msg
    git(gp, "update-ref", "refs/heads/main", git(wt, "rev-parse", "HEAD"))  # main already has it
    res = exp.merge(gp, exp_id)
    assert not res["merged"] and "nothing to merge" in step(res, "tree")["message"]


def test_the_runs_are_hard_linked_or_copied(gp, monkeypatch):
    exp_id, wt = make_exp(gp)
    monkeypatch.setattr(os, "link", lambda *a: (_ for _ in ()).throw(OSError("cross-device")))
    folder, created = landing.archive_runs(gp, wt, exp_id)
    assert (
        created
        and (folder / "seed-1" / "run.json").read_text()
        == (wt / "runs" / exp_id / "seed-1" / "run.json").read_text()
    )
    again, created = landing.archive_runs(gp, wt, exp_id)
    assert again == folder and not created
    assert landing.archive_runs(gp, wt, "E999") == (None, False)


def test_a_failed_merge_keeps_an_archive_that_was_there_before(gp, monkeypatch):
    exp_id, _ = make_exp(gp)
    keep = gp / "runs" / "archive" / exp_id
    keep.mkdir(parents=True)
    (keep / "old.txt").write_text("kept")
    monkeypatch.setattr(mergetree, "advance", lambda *a: (_ for _ in ()).throw(OSError("no")))
    with pytest.raises(OSError):
        exp.merge(gp, exp_id)
    assert (keep / "old.txt").read_text() == "kept"


def test_a_failure_after_main_moved_without_a_checkout_puts_it_back(gp, monkeypatch):
    from test_exp_gate import fail_when_state_becomes_merged

    exp_id, _ = make_exp(gp)
    before = git(gp, "rev-parse", "main")
    fail_when_state_becomes_merged(monkeypatch, exp_id)
    with pytest.raises(OSError):
        exp.merge(gp, exp_id)
    assert git(gp, "rev-parse", "main") == before
    assert mergetree.put_back(gp, "main", before, "0" * 40) is None  # not where it was moved to


def test_a_recovered_merge_needs_main_to_say_merged(gp):
    exp_id, wt = make_exp(gp)
    git(gp, "update-ref", "refs/heads/main", git(wt, "rev-parse", "HEAD"))  # planned row on main
    assert landing._recovered(gp, exp_id, exp.registry.get(gp, exp_id), "main") is None
    git(gp, "rm", "-q", "--cached", "-r", "--ignore-unmatch", "x")
    entry = exp.registry.get(gp, exp_id)
    git(gp, "update-ref", "refs/heads/main", git(gp, "rev-parse", "dev"))
    assert landing._recovered(gp, exp_id, entry, "main") is None  # branch not in main


def test_close_refuses_an_open_merge_and_a_branch_without_its_row(gp):
    exp_id, wt = make_exp(gp)
    (wt / "e002.txt").write_text("b")
    git(wt, "commit", "-qam", "b")
    git(gp, "checkout", "-q", "main")
    (gp / "e002.txt").write_text("m")
    git(gp, "add", "-A")
    git(gp, "commit", "-qm", "m")
    git(gp, "checkout", "-q", "dev")
    assert not exp.update(gp, exp_id)["ok"]
    with pytest.raises(exp.ExpError, match="a merge is open"):
        exp.close(gp, exp_id, "no", discard_uncommitted=True)
    git(wt, "merge", "--abort")
    git(wt, "rm", "-q", "-f", "configs/exp/E002.yaml")
    explog.write_rows(wt / "experiments" / "LOG.md", [])
    git(wt, "commit", "-qam", "drop the row and the config")
    with pytest.raises(exp.ExpError, match="has no row in the log of its branch"):
        exp.close(gp, exp_id, "no")


def test_close_without_a_config_file_and_with_a_missing_main(gp):
    exp_id, wt = make_exp(gp)
    git(wt, "rm", "-q", "-f", "configs/exp/E002.yaml")
    git(wt, "commit", "-qm", "no config")
    assert exp.close(gp, exp_id, "no config to keep")["logged"]
    other, _ = make_exp(gp, "other")
    gproject.update_config(gp, {"default_branch": "ghost"})
    with pytest.raises(exp.ExpError, match="'ghost' does not exist"):
        exp.close(gp, other, "no")


def test_update_leaves_a_modify_delete_conflict_of_the_log_alone(gp):
    exp_id, _wt = make_exp(gp)
    git(gp, "checkout", "-q", "main")
    git(gp, "rm", "-q", "experiments/LOG.md")
    git(gp, "commit", "-qm", "main drops the log")
    git(gp, "checkout", "-q", "dev")
    res = exp.update(gp, exp_id)
    assert not res["ok"] and not res["log_union"] and "experiments/LOG.md" in res["conflicts"]


# ------------------------------------------------------------------------------------ plumbing


def test_git_failures_are_exp_errors(gp):
    with pytest.raises(exp.ExpError):
        mergetree.git(gp, "frobnicate")
    with pytest.raises(exp.ExpError):
        mergetree._with_index(gp, gp / ".dlnet" / "idx-test", "read-tree", "0" * 40)
    with pytest.raises(exp.ExpError):
        mergetree.merge_tree(gp, "0" * 40, "1" * 40)


def test_the_log_on_one_side_only_or_malformed_is_a_conflict_with_a_note(gp):
    _exp_id, wt = make_exp(gp)
    main, head = git(gp, "rev-parse", "main"), git(wt, "rev-parse", "HEAD")
    git(gp, "checkout", "-q", "main")
    git(gp, "rm", "-q", "experiments/LOG.md")
    git(gp, "commit", "-qm", "no log on main")
    out = mergetree.merge_tree(gp, git(gp, "rev-parse", "main"), head)
    assert out["tree"] is None and "exists on one side only" in out["notes"][0]
    git(gp, "checkout", "-q", "-f", "dev")
    git(gp, "update-ref", "refs/heads/main", main)
    log = gp / "experiments" / "LOG.md"
    git(gp, "checkout", "-q", "main")
    log.write_text(log.read_text() + "| E001 | dup |\n")  # a row of two cells
    git(gp, "commit", "-qam", "garbage in the log")
    out = mergetree.merge_tree(gp, git(gp, "rev-parse", "main"), head)
    assert out["tree"] is None and out["notes"]


def test_a_repository_without_an_identity_still_commits(gp, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "nohome"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key in ("user.name", "user.email"):
        git(gp, "config", "--unset", key)
    tree = git(gp, "rev-parse", "main^{tree}")
    sha = mergetree.commit_of(gp, tree, [git(gp, "rev-parse", "main")], "m")
    assert git(gp, "log", "-1", "--format=%an <%ae>", sha) == "DLNet <dlnet@local>"


# ------------------------------------------------------------------------------------ verdict


def test_run_problems_for_no_runs_and_result_text_without_a_test_number():
    probs = verdict.run_problems(
        [], [], exp_id="E9", is_ancestor=lambda sha: True, metric="val_acc"
    )
    assert probs == [{"run": "", "problem": "E9 has no runs: train it first (runs/E9/)"}]
    v = {"metric": "val_acc", "mean_exp": 0.9, "mean_baseline": 0.8, "delta": 0.1, "n": 3,
         "p_adj": None, "test": {"test_acc": {"exp": None, "baseline": 0.7}}}  # fmt: skip
    assert (
        verdict.result_text(v, {"id": "E1", "best_id": "E1", "best_score": 0.8}, 2)
        == "val_acc=0.9000 vs E1 0.8000 (delta +0.1000, n=3); validated 2x"
    )


# ------------------------------------------------------------------------------------ CLI


def test_cli_close_with_nothing_to_report(gp, capsys):
    exp_id, _ = make_exp(gp)
    assert cli.main(["exp", "close", exp_id, "--repo", str(gp), "--reason", "gone",
                     "--discard-runs", "--delete-branch", "--json"]) == 0  # fmt: skip
    res = json.loads(capsys.readouterr().out)
    assert res["archived_runs"] is None and res["branch"] is None
    other, _ = make_exp(gp, "again")
    assert cli.main(["exp", "close", other, "--repo", str(gp), "--reason", "gone", "--discard-runs",
                     "--delete-branch"]) == 0  # fmt: skip
    assert "log commit on main" in capsys.readouterr().out


def test_a_run_records_its_epochs_and_the_split_the_gate_compares(gp):
    from dlnet.project import runinfo

    cfg = {"seed": 3, "train": {"epochs": 7}, "data": {"splits": "splits/splits.json"}}
    state = runinfo.git_state(gp)
    info = runinfo.finish_run(gp, "E001", cfg=cfg, state=state, metrics={"val_acc": 0.5})
    assert info["epochs"] == 7 and len(info["split_sha256"]) == 64
    bare = runinfo.finish_run(gp, "E001", cfg={"seed": 1}, state=state, metrics={})
    assert bare["epochs"] is None and bare["split_sha256"] == ""
    gone = {"data": {"splits": "splits/none.json"}, "train": 5}
    assert runinfo.split_digest(gp, gone) == "" and runinfo.split_digest(gp, {"data": 3}) == ""
    assert json.loads((gp / "runs" / "E001" / "run.json").read_text())["epochs"] is None
