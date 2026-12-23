"""The three gaps of package 1 and the pieces of the gate that need no project: an agent cannot turn
protect_main off, `exp merge|close` need the permission `full`, a push refspec gets nowhere, the log
merges by row, the verdict's rules, and the chat runner names the permission level."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from chat_fakes import calls, install
from exp_gate_fixtures import git, make_exp, make_project

from dlnet import cli, exp
from dlnet.chat import runner
from dlnet.chat.store import ChatStore
from dlnet.cli_util import CliError
from dlnet.gitops import commit as gcommit
from dlnet.gitops import guard, versions
from dlnet.gitops import project as gproject
from dlnet.gitops.github import GhError
from dlnet.gitops.repo import GitError
from dlnet.project import explog


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    return make_project(tmp_path)


# ------------------------------------------------------------------------------------ gap (a)


def test_an_agent_session_cannot_switch_protect_main_off(gp, monkeypatch):
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    for call in (
        lambda: exp.set_protect_main(gp, False),
        lambda: gproject.update_config(gp, {"protect_main": "false"}),
        lambda: gproject.update_config(gp, {" default_branch ": "dev"}),
    ):
        with pytest.raises(GitError, match="agent cannot change"):
            call()
    assert exp.protect_main(gp) is True
    with pytest.raises(CliError, match="agent cannot change protect_main"):
        cli.main(["project", "config", "--repo", str(gp), "--set", "protect_main=false"])
    assert gproject.update_config(gp, {"note": "other keys are fine"})["note"]
    monkeypatch.delenv(guard.AGENT_ENV)
    exp.set_protect_main(gp, False)  # a person can
    assert exp.protect_main(gp) is False


def test_a_handler_that_serves_an_agent_is_refused_without_the_env_variable(gp):
    with pytest.raises(GitError, match="agent cannot change"):
        gproject.update_config(gp, {"protect_main": "false"}, via_agent=True)
    assert guard.agent_denied("x", via_agent=True, level="accept_edits")
    assert guard.agent_denied("x", via_agent=True, level="full") is None
    assert guard.agent_denied("x") is None  # a person


# ------------------------------------------------------------------------------------ gap (b)


@pytest.mark.parametrize("level", ["", "ask", "approve_safe", "accept_edits", "bogus"])
def test_an_agent_below_full_cannot_merge_or_close(gp, monkeypatch, level):
    exp_id, wt = make_exp(gp)
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    if level:
        monkeypatch.setenv(guard.LEVEL_ENV, level)
    before = git(gp, "rev-parse", "main")
    with pytest.raises(exp.ExpError, match="agent cannot merge an experiment into main"):
        exp.merge(gp, exp_id)
    with pytest.raises(exp.ExpError, match="agent cannot close an experiment"):
        exp.close(gp, exp_id, "no")
    with pytest.raises(exp.ExpError, match="allow it for this session"):
        exp.merge(gp, exp_id, via_agent=True, level=level or "ask")
    assert git(gp, "rev-parse", "main") == before and wt.exists()
    assert exp.validate(gp, exp_id)["ok"]  # validate only reads: an agent may ask


def test_an_agent_at_full_may_merge_and_close(gp, monkeypatch):
    a, _ = make_exp(gp)
    b, _wt = make_exp(gp, "other", values={1: 0.5, 2: 0.51, 3: 0.49})
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    monkeypatch.setenv(guard.LEVEL_ENV, "full")
    assert exp.merge(gp, a)["merged"]
    assert exp.close(gp, b, "worse")["state"] == "rejected"


def test_the_chat_runner_names_the_permission_level_to_the_agent(gp, tmp_path, monkeypatch):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    got = exp.start(gp, "one")
    store = ChatStore(tmp_path / "ws")
    uid = store.create().uid
    turn = runner.start_turn(store, uid, "hi", cwd=got["abs_path"], permission="accept_edits",
                             env=exp.agent_env(gp, got["id"]))  # fmt: skip
    assert turn.wait(30)
    (call,) = calls(log)
    assert call["env"][guard.LEVEL_ENV] == "accept_edits" and call["env"][guard.AGENT_ENV] == "1"


# ------------------------------------------------------------------------------------ gap (c)


def ls_remote(remote: Path) -> str:
    res = subprocess.run(
        ["git", "ls-remote", str(remote)], check=False, capture_output=True, text=True, cwd=remote
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


def remote_of(gp: Path, tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git(gp, "remote", "add", "origin", str(remote))
    return remote


@pytest.mark.parametrize(
    "ref",
    [
        "HEAD:main", "+dlnet/exp/E001-x", "a:b", "refs/tags/exp/E002", ":main", "+main",
        "refs/heads/main", "-main", "main:dlnet/exp/E002-x", "main/", "bad..name", "a b",
        "exp/E002",
    ],
)  # fmt: skip
def test_a_refspec_never_gets_around_the_push_rules(gp, tmp_path, ref):
    remote_of(gp, tmp_path)
    _exp_id, _ = make_exp(gp)
    git(gp, "tag", "exp/E002")
    with pytest.raises(GitError, match="plain branch name|not a local branch"):
        gcommit.push(gp, branch=ref, check_first_push=False)
    assert ls_remote(tmp_path / "remote.git") == ""


def test_a_plain_branch_still_pushes_and_names_the_full_ref(gp, tmp_path):
    remote = remote_of(gp, tmp_path)
    git(gp, "tag", "exp/E002")
    res = gcommit.push(gp, branch="main", check_first_push=False)
    assert res["branch"] == "main"
    out = ls_remote(remote)
    assert "refs/heads/main" in out and "exp/E002" not in out
    assert guard.plain_branch(gp, "dev") == "dev"


def test_an_experiment_tag_is_never_pushed_by_a_release(gp, tmp_path):
    remote = remote_of(gp, tmp_path)
    git(gp, "tag", "exp/E002")
    with pytest.raises(GitError, match="experiment tags stay local"):
        versions.release_version(gp, "exp/E002", push_tag=True)
    assert ls_remote(remote) == ""
    git(gp, "tag", "v1")
    assert guard.tag_refusal("v1") is None
    with pytest.raises(GhError):  # gh is not installed in the tests: the tag push itself worked
        versions.release_version(gp, "v1", push_tag=True)
    assert "refs/tags/v1" in ls_remote(remote)


# ------------------------------------------------------------------------------------ the log


HEAD = "| ID | hypothesis | config | commit | data | result | mlflow | status |\n|---|---|---|---|---|---|---|---|\n"


def log(*rows: str, before: str = "# Log\n\n", after: str = "") -> str:
    return before + HEAD + "".join(f"| {r} |\n" for r in rows) + after


R1 = "E001 | a | c | - | - | - | - | done"
R2 = "E002 | b | c | - | - | - | - | planned"
R3 = "E003 | c | c | - | - | - | - | planned"
R4 = "E004 | d | c | - | - | - | - | planned"


def test_merge_text_takes_the_union_by_id_in_either_direction():
    base = log(R1)
    ours, theirs = log(R1, R3), log(R1, R2, R4)
    merged = explog.merge_text(base, ours, theirs)
    assert [r["ID"] for r in explog.split(merged)[1]] == ["E001", "E002", "E003", "E004"]
    assert explog.merge_text(base, theirs, ours) == merged
    assert merged.startswith("# Log")


def test_merge_text_follows_the_side_that_changed_and_agrees_with_itself():
    base = log(R1, R2)
    changed = R2.replace("planned", "running")
    assert explog.merge_text(base, log(R1, changed), log(R1, R2, R3)).count("running") == 1
    assert "E003" in explog.merge_text(base, log(R1, changed), log(R1, changed, R3))
    gone = explog.merge_text(base, log(R1), log(R1, R2))  # ours deleted E002, theirs left it
    assert "E002" not in gone
    assert "E002" not in explog.merge_text(base, log(R1), log(R1))
    assert explog.merge_text(None, log(R1), log(R1, R2)).count("E00") == 2


def test_merge_text_refuses_the_same_id_changed_apart_and_other_text():
    base = log(R1, R2)
    with pytest.raises(explog.LogConflict, match="E002") as err:
        explog.merge_text(base, log(R1, R2.replace("planned", "running")),
                          log(R1, R2.replace("planned", "failed")))  # fmt: skip
    assert err.value.ids == ["E002"]
    with pytest.raises(explog.LogConflict, match="outside the table"):
        explog.merge_text(base, log(R1, R2, before="# One\n\n"), log(R1, R2, before="# Two\n\n"))
    with pytest.raises(explog.LogError, match="twice"):
        explog.merge_text(base, log(R1, R1), log(R1))
    assert "# Mine" in explog.merge_text(base, log(R1, R2, before="# Mine\n\n"), log(R1, R2, R3))
