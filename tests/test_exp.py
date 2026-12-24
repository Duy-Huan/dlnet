"""Experiment worktrees (dlnet/exp/): start, list, status, update, registry, locks, data links,
protect_main, run tags and the CLI. Real git in a temporary folder; the agent CLIs are fakes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from chat_fakes import calls, install

from dlnet import cli, exp, mlflow_log
from dlnet.chat import runner
from dlnet.chat.store import ChatError, ChatStore
from dlnet.cli_util import CliError
from dlnet.exp import data as exp_data
from dlnet.exp import lifecycle, locks, paths, registry
from dlnet.gitops import commit as gcommit
from dlnet.gitops import guard
from dlnet.gitops import project as gproject
from dlnet.gitops.repo import GitError
from dlnet.project import check, experiments, explog, manifest, runinfo, template


def git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return res.stdout


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    monkeypatch.delenv(guard.AGENT_ENV, raising=False)


@pytest.fixture
def proj(tmp_path) -> Path:
    """A research project in a folder whose name has a space; HEAD is `dev`, `main` is clean."""
    return Path(template.create_project("demo lab", tmp_path / "my work", git=True)["path"])


def commit_all(root: Path, msg: str = "wip") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD").strip()


def on_main(root: Path) -> None:
    git(root, "checkout", "-q", "main")


# ------------------------------------------------------------------------------------ start


def test_start_creates_worktree_branch_row_config_and_registry(proj):
    got = exp.start(proj, "Wider MLP beats the base", agent="codex", model="m1")
    assert got["id"] == "E001" and got["branch"] == "dlnet/exp/E001-wider-mlp-beats-the-base"
    wt = Path(got["abs_path"])
    assert wt == (proj / ".dlnet" / "worktrees" / "E001").resolve() and wt.is_dir()
    assert git(wt, "rev-parse", "--abbrev-ref", "HEAD").strip() == got["branch"]
    assert (wt / "configs" / "exp" / "E001.yaml").is_file()
    (row,) = explog.read_rows(wt / "experiments" / "LOG.md")
    assert (row["ID"], row["status"], row["hypothesis"]) == ("E001", "planned", got["hypothesis"])
    assert git(wt, "status", "--porcelain").strip() == ""  # row and config are committed
    entry = registry.get(proj, "E001")
    assert entry["branch"] == got["branch"] and entry["agent"] == "codex"
    assert entry["model"] == "m1" and entry["state"] == "active"
    assert entry["base"] == "main" and entry["base_sha"] == git(proj, "rev-parse", "main").strip()
    assert entry["mlflow_experiment"] == "demo lab/E001"
    assert git(proj, "status", "--porcelain").strip() == ""  # `.dlnet/` never shows on main
    common = Path(git(proj, "rev-parse", "--git-common-dir").strip())
    common = common if common.is_absolute() else proj / common
    assert ".dlnet/" in (common / "info" / "exclude").read_text().splitlines()
    assert json.loads(registry.registry_path(proj).read_text())["version"] == 1
    assert not (proj / "experiments" / "LOG.md").read_text().count("E001")  # main is untouched


def test_start_numbers_follow_log_registry_and_branches(proj):
    first = exp.start(proj, "one")
    second = exp.start(proj, "two")
    assert (first["id"], second["id"]) == ("E001", "E002")
    git(proj, "branch", "dlnet/exp/E003-left-over", "main")  # a branch with no registry entry
    assert exp.start(proj, "three")["id"] == "E004"


def test_start_adopts_a_planned_row_without_a_hypothesis(proj):
    on_main(proj)
    made = experiments.new_experiment(proj, "from exp new")
    commit_all(proj, "plan")
    got = exp.start(proj, exp_id=made["id"])
    assert got["hypothesis"] == "from exp new" and got["id"] == "E001"
    wt = Path(got["abs_path"])
    assert len(explog.read_rows(wt / "experiments" / "LOG.md")) == 1  # no second row


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"exp_id": "E007"}, "needs a hypothesis"),
        ({"exp_id": "7", "hypothesis": "x"}, "bad experiment ID"),
        ({"hypothesis": "   "}, "hypothesis is empty"),
        ({"hypothesis": "x", "agent": "bard"}, "unknown agent"),
        ({"hypothesis": "x", "base": "nope"}, "base 'nope' is not a branch"),
        ({"hypothesis": "x", "exp_id": "E001", "base": "main"}, None),
    ],
)
def test_start_refuses_bad_input(proj, kwargs, message):
    if message is None:
        assert exp.start(proj, **kwargs)["id"] == "E001"
        return
    with pytest.raises(exp.ExpError, match=message):
        exp.start(proj, **kwargs)
    assert registry.entries(proj) == {} and not (proj / ".dlnet" / "worktrees").exists()


def test_start_refuses_a_folder_that_is_not_a_git_repository(tmp_path):
    plain = tmp_path / "plain dir"
    plain.mkdir()
    with pytest.raises(exp.ExpError, match="not a git repository"):
        exp.start(plain, "x")
    with pytest.raises(exp.ExpError, match="does not exist"):
        exp.start(tmp_path / "missing", "x")


def test_start_refuses_a_repository_that_is_not_a_research_project(tmp_path):
    bare = Path(gproject.new_project(tmp_path / "bare", git_init=True)["path"])
    with pytest.raises(exp.ExpError, match="not a research project"):
        exp.start(bare, "x", base="main")


def test_start_refuses_a_dirty_main(proj):
    on_main(proj)
    (proj / "notes.txt").write_text("uncommitted")
    with pytest.raises(exp.ExpError, match=r"main has uncommitted changes.*notes\.txt"):
        exp.start(proj, "x")
    assert registry.entries(proj) == {}
    git(proj, "checkout", "-q", "dev")  # main is not checked out anywhere: nothing to be dirty
    assert exp.start(proj, "x")["id"] == "E001"


def test_start_refuses_an_id_that_exists(proj):
    exp.start(proj, "first")
    with pytest.raises(exp.ExpError, match="E001 already exists"):
        exp.start(proj, "again", exp_id="E001")
    # the id is in the log of main with a hypothesis given: say so
    on_main(proj)
    log = proj / "experiments" / "LOG.md"
    explog.append_row(log, {"ID": "E009", "hypothesis": "h", "config": "-", "status": "planned"})
    commit_all(proj, "row")
    with pytest.raises(exp.ExpError, match="E009 is already in the log"):
        exp.start(proj, "other words", exp_id="E009")
    explog.append_row(log, {"ID": "E010", "hypothesis": "h", "config": "-", "status": "done"})
    commit_all(proj, "row 2")
    with pytest.raises(exp.ExpError, match="E010 is not planned"):
        exp.start(proj, exp_id="E010")
    git(proj, "branch", "dlnet/archive/E020", "main")
    with pytest.raises(exp.ExpError, match="E020 already exists"):
        exp.start(proj, "x", exp_id="E020")


def test_start_refuses_when_the_folder_is_in_the_way(proj):
    stray = proj / ".dlnet" / "worktrees" / "E001"
    stray.mkdir(parents=True)
    with pytest.raises(exp.ExpError, match="E001 already exists"):
        exp.start(proj, "x", exp_id="E001")


def test_failed_start_leaves_nothing_behind(proj, monkeypatch):
    def boom(*a, **k):
        raise exp_data.ExpError("link failed")

    monkeypatch.setattr(lifecycle, "link_data", boom)
    with pytest.raises(exp.ExpError, match="link failed"):
        exp.start(proj, "x")
    assert registry.entries(proj) == {}
    assert git(proj, "branch", "--list", "dlnet/exp/*").strip() == ""
    assert ".dlnet/worktrees" not in git(proj, "worktree", "list")
    monkeypatch.undo()
    assert exp.start(proj, "x")["id"] == "E001"  # the number is free again


def test_two_starts_at_the_same_time_get_different_ids(proj):
    out: list = []

    def go(text):
        try:
            out.append(exp.start(proj, text)["id"])
        except exp.ExpError as e:  # pragma: no cover - the test fails on it below
            out.append(repr(e))

    threads = [threading.Thread(target=go, args=(f"idea {i}",)) for i in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(out) == ["E001", "E002", "E003"]
    assert sorted(registry.entries(proj)) == ["E001", "E002", "E003"]


def test_two_starts_with_the_same_id_only_one_wins(proj):
    out: list = []

    def go():
        try:
            out.append(exp.start(proj, "same", exp_id="E005")["id"])
        except exp.ExpError as e:
            out.append("refused: " + str(e))

    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(o[:7] for o in out) == ["E005", "refused"] or any(o == "E005" for o in out)
    assert sum(o == "E005" for o in out) == 1 and sum("already exists" in o for o in out) == 1


def test_start_from_a_detached_head_and_from_another_base(proj):
    sha = git(proj, "rev-parse", "main").strip()
    git(proj, "checkout", "-q", "--detach", sha)
    got = exp.start(proj, "from detached")
    assert got["base_sha"] == sha
    git(proj, "branch", "side", "main")
    other = exp.start(proj, "from side", base="side")
    assert (other["base"], other["base_sha"]) == ("side", sha)


def test_start_works_from_inside_an_experiment_worktree(proj):
    first = exp.start(proj, "one")
    second = exp.start(first["abs_path"], "two")
    assert second["id"] == "E002"
    assert Path(second["abs_path"]).parent == Path(first["abs_path"]).parent


# ------------------------------------------------------------------------------------ data


def put_data(root: Path) -> None:
    on_main(root)
    (root / "data" / "sub").mkdir(parents=True, exist_ok=True)
    (root / "data" / "dataset.npz").write_bytes(b"A" * 10)
    (root / "data" / "sub" / "more.bin").write_bytes(b"B" * 5)
    manifest.write(root)
    commit_all(root, "data manifest")  # the data files themselves are ignored


def test_the_data_of_the_project_is_linked_not_copied(proj):
    put_data(proj)
    got = exp.start(proj, "uses data")
    wt = Path(got["abs_path"])
    link = wt / "data" / "dataset.npz"
    assert link.is_symlink() and link.resolve() == (proj / "data" / "dataset.npz").resolve()
    assert (wt / "data" / "sub" / "more.bin").read_bytes() == b"B" * 5
    assert (wt / "data" / "manifest.json").is_file() and not (
        wt / "data" / "manifest.json"
    ).is_symlink()
    assert git(wt, "status", "--porcelain").strip() == ""  # the links are ignored
    assert manifest.verify(wt) == []
    rep = check.check_research(wt)
    assert not [e for e in rep["errors"] if e["kind"].startswith("data")]


def test_update_links_new_data_and_drops_dead_links(proj):
    put_data(proj)
    wt = Path(exp.start(proj, "x")["abs_path"])
    (proj / "data" / "later.csv").write_text("1,2\n")
    (proj / "data" / "sub" / "more.bin").unlink()
    exp.update(proj, "E001")
    assert (wt / "data" / "later.csv").is_symlink()
    assert not (wt / "data" / "sub" / "more.bin").is_symlink()
    assert not os.path.lexists(wt / "data" / "sub" / "more.bin")


def test_a_project_without_data_needs_no_links(proj):
    assert exp_data.link_data(proj, Path(exp.start(proj, "x")["abs_path"])) == 0


def test_link_failure_is_explained(proj, monkeypatch):
    put_data(proj)

    def deny(*a, **k):
        raise OSError("no symlinks here")

    monkeypatch.setattr(os, "symlink", deny)
    with pytest.raises(exp.ExpError, match="cannot link data/dataset.npz.*no symlinks here"):
        exp.start(proj, "x")


# ------------------------------------------------------------------------------------ list / status


def test_list_and_status_report_the_experiments(proj):
    exp.start(proj, "one", agent="claude")
    exp.start(proj, "two")
    rows = exp.list_experiments(proj)
    assert [r["id"] for r in rows] == ["E001", "E002"]
    assert rows[0]["exists"] and rows[0]["dirty"] is False and rows[0]["behind"] == 0
    st = exp.status(proj, "E001")
    assert st["agent"] == "claude" and st["log"]["status"] == "planned" and st["ahead"] == 1
    assert st["detached"] is False and st["running"] == [] and st["runs"] == []
    assert st["merge_base"] == st["base_sha"] and st["base_tip"] == st["base_sha"]
    wt = Path(st["abs_path"])
    (wt / "scratch.txt").write_text("x")
    assert exp.status(proj, "E001")["dirty"] is True
    with pytest.raises(exp.ExpError, match="no experiment worktree E404"):
        exp.status(proj, "E404")
    with pytest.raises(exp.ExpError, match="bad experiment ID"):
        exp.status(proj, "nope")


def test_status_sees_main_moving_ahead(proj):
    exp.start(proj, "one")
    on_main(proj)
    (proj / "README.md").write_text("changed on main\n")
    commit_all(proj, "main moves")
    st = exp.status(proj, "E001")
    assert st["behind"] == 1 and st["base_tip"] != st["base_sha"]


def test_the_older_worktrees_are_listed_but_are_not_experiments(proj):
    from dlnet.gitops import worktrees

    worktrees.add_worktree(proj, "scratch")
    exp.start(proj, "one")
    assert [r["id"] for r in exp.list_experiments(proj)] == ["E001"]
    others = exp.other_worktrees(proj)
    assert [Path(r["path"]).name for r in others] == ["scratch"]
    assert registry.get(proj, "scratch") is None


def test_a_worktree_folder_deleted_by_hand_is_reported_and_restored_by_update(proj, tmp_path):
    put_data(proj)
    got = exp.start(proj, "x")
    wt = Path(got["abs_path"])
    import shutil

    shutil.rmtree(wt)
    st = exp.status(proj, "E001")
    assert st["exists"] is False and st["dirty"] is False and st["running"] == []
    assert [r["exists"] for r in exp.list_experiments(proj)] == [False]
    with pytest.raises(exp.ExpError, match="E001 already exists"):
        exp.start(proj, "again", exp_id="E001")
    res = exp.update(proj, "E001")
    assert res["restored"] is True and res["ok"] is True
    assert wt.is_dir() and (wt / "data" / "dataset.npz").is_symlink()
    assert git(wt, "rev-parse", "--abbrev-ref", "HEAD").strip() == got["branch"]


def test_a_missing_branch_cannot_be_restored(proj):
    got = exp.start(proj, "x")
    import shutil

    shutil.rmtree(got["abs_path"])
    git(proj, "worktree", "prune")
    git(proj, "branch", "-D", got["branch"])
    with pytest.raises(exp.ExpError, match="branch .* is gone"):
        exp.update(proj, "E001")


# ------------------------------------------------------------------------------------ update


def test_update_merges_main_into_the_experiment(proj):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    on_main(proj)
    (proj / "README.md").write_text("main news\n")
    tip = commit_all(proj, "main moves")
    res = exp.update(proj, "E001")
    assert res["ok"] and res["merged"] and not res["conflicts"] and res["restored"] is False
    assert (wt / "README.md").read_text() == "main news\n"
    assert git(wt, "rev-parse", "--verify", f"{tip}^{{commit}}").strip() == tip
    assert exp.status(proj, "E001")["behind"] == 0
    assert registry.get(proj, "E001")["synced_sha"] == tip
    again = exp.update(proj, "E001")
    assert again["ok"] and again["merged"] is False


def test_update_lists_conflicts_and_resolves_nothing(proj):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    (wt / "README.md").write_text("experiment side\n")
    commit_all(wt, "exp edit")
    on_main(proj)
    (proj / "README.md").write_text("main side\n")
    commit_all(proj, "main edit")
    res = exp.update(proj, "E001")
    assert res["ok"] is False and res["conflicts"] == ["README.md"] and res["merging"] is True
    assert "<<<<<<<" in (wt / "README.md").read_text()  # left for the user: nothing was decided
    assert exp.status(proj, "E001")["conflicts"] == ["README.md"]
    with pytest.raises(exp.ExpError, match="merge in progress"):
        exp.update(proj, "E001")
    assert registry.get(proj, "E001").get("synced_sha") is None


def test_update_refuses_a_dirty_tree_a_detached_head_and_a_gone_base(proj):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    (wt / "x.txt").write_text("dirty")
    with pytest.raises(exp.ExpError, match="uncommitted changes"):
        exp.update(proj, "E001")
    (wt / "x.txt").unlink()
    git(wt, "checkout", "-q", "--detach")
    with pytest.raises(exp.ExpError, match="detached HEAD"):
        exp.update(proj, "E001")
    assert exp.status(proj, "E001")["detached"] is True
    git(wt, "checkout", "-q", got["branch"])
    git(proj, "branch", "-m", "main", "trunk")
    with pytest.raises(exp.ExpError, match="base 'main' is not a branch"):
        exp.update(proj, "E001")


def test_update_refuses_while_something_runs_there(proj):
    got = exp.start(proj, "one")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], cwd=got["abs_path"]
    )
    try:
        with pytest.raises(exp.ExpError, match=rf"something runs in .*E001.*pid {proc.pid}"):
            exp.update(proj, "E001")
    finally:
        proc.kill()
        proc.wait()
    assert exp.update(proj, "E001")["ok"]


# ------------------------------------------------------------------------------------ running_in, agents


def test_running_in_finds_processes_and_live_agents(proj):
    got = exp.start(proj, "one")
    assert exp.running_in(proj, "E001") == []
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], cwd=got["abs_path"]
    )
    try:
        (item,) = exp.running_in(proj, "E001")
        assert item["kind"] == "process" and item["pid"] == proc.pid
        assert "time.sleep" in item["command"]
        assert [r["running"] for r in exp.list_experiments(proj)] == [1]
    finally:
        proc.kill()
        proc.wait()
    assert exp.running_in(proj, "E001") == []
    assert exp.running_in(proj, "E404") == []


def test_one_writing_agent_per_worktree_a_second_is_read_only(proj):
    exp.start(proj, "one")
    first = exp.claim_agent(proj, "E001", session="aaa")
    assert first["role"] == "writer"
    second = exp.claim_agent(proj, "E001", session="bbb")
    assert second["role"] == "reader"
    assert exp.claim_agent(proj, "E001", session="aaa")["role"] == "writer"  # same session again
    kinds = {i["session"]: i["role"] for i in exp.running_in(proj, "E001") if i["kind"] == "agent"}
    assert kinds == {"aaa": "writer", "bbb": "reader"}
    exp.release_agent(proj, "E001", "aaa")
    assert exp.claim_agent(proj, "E001", session="bbb")["role"] == "writer"
    exp.release_agent(proj, "E001", "bbb")
    exp.release_agent(proj, "E001", "nobody")
    assert exp.running_in(proj, "E001") == []


def test_a_dead_agent_loses_its_claim(proj):
    exp.start(proj, "one")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    exp.claim_agent(proj, "E001", session="gone", pid=dead.pid)
    assert exp.running_in(proj, "E001") == []
    assert exp.claim_agent(proj, "E001", session="new")["role"] == "writer"
    with pytest.raises(exp.ExpError, match="no experiment worktree"):
        exp.claim_agent(proj, "E009", session="x")


def test_agent_env_pins_the_session(proj):
    got = exp.start(proj, "one")
    env = exp.agent_env(proj, "E001")
    assert env["DLNET_EXP"] == "E001" and env["DLNET_EXP_BRANCH"] == got["branch"]
    assert env["MLFLOW_EXPERIMENT_NAME"] == "demo lab/E001"
    assert env["DLNET_EXP_ROOT"] == str(Path(got["abs_path"]))


# ------------------------------------------------------------------------------------ registry, locks


def test_registry_writes_are_atomic_and_locked(proj):
    registry.update(proj, lambda e: e.setdefault("E500", {"id": "E500"}))
    assert registry.get(proj, "E500") == {"id": "E500"}
    assert not list(registry.registry_path(proj).parent.glob("*.tmp"))
    registry.update(proj, lambda e: e.pop("E500"))
    assert registry.entries(proj) == {}
    registry.registry_path(proj).write_text("not json")
    with pytest.raises(exp.ExpError, match="registry .* is not valid JSON"):
        registry.entries(proj)


def test_the_lock_waits_and_times_out(tmp_path):
    path = tmp_path / "l" / "x.lock"
    with (
        locks.file_lock(path),
        pytest.raises(exp.ExpError, match="busy"),
        locks.file_lock(path, timeout=0.2, what="the test"),
    ):
        pytest.fail("the lock was taken twice")  # pragma: no cover
    with locks.file_lock(path, timeout=0.2):
        pass


def test_main_lock_is_exclusive_and_names_its_owner(proj):
    with exp.main_lock(proj, "merge E001"):
        owner = json.loads((proj / ".dlnet" / "locks" / "main.lock").read_text())
        assert owner["what"] == "merge E001" and owner["pid"] == os.getpid()
        with (
            pytest.raises(exp.ExpError, match="merge E001"),
            exp.main_lock(proj, "second", timeout=0.2),
        ):
            pytest.fail("two writers on main")  # pragma: no cover
    with exp.main_lock(proj, "after", timeout=0.2):
        pass


def test_main_lock_with_an_unreadable_owner_still_times_out(proj):
    lock = proj / ".dlnet" / "locks" / "main.lock"
    with exp.main_lock(proj, "a"):
        lock.write_text("not json")
        with pytest.raises(exp.ExpError, match="busy"), exp.main_lock(proj, "b", timeout=0.2):
            pytest.fail("two writers on main")  # pragma: no cover


# ------------------------------------------------------------------------------------ the log and runs


def test_log_rows_read_main_without_a_checkout(proj):
    exp.start(proj, "one")
    assert exp.log_rows(proj, "main") == []
    on_main(proj)
    explog.append_row(proj / "experiments" / "LOG.md", {"ID": "E050", "status": "done"})
    commit_all(proj, "row")
    assert [r["ID"] for r in exp.log_rows(proj, "main")] == ["E050"]
    assert [r["ID"] for r in exp.log_rows(proj)] == ["E050"]  # the default is the base branch
    with pytest.raises(exp.ExpError, match="no experiment log at 'nope'"):
        exp.log_rows(proj, "nope")


def test_runs_lists_every_run_with_commit_and_seed(proj):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    for rel, seed in (("E001/run.json", 1), ("E001/seed-2/run.json", 2)):
        path = wt / "runs" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id": "E001", "commit": "abc", "dirty": False, "seed": seed,
                                    "metrics": {"val_acc": 0.5}, "status": "done"}))  # fmt: skip
    (wt / "runs" / "E001" / "seed-3").mkdir()
    (wt / "runs" / "E001" / "seed-3" / "run.json").write_text("not json")
    rows = exp.runs(proj, "E001")
    assert [(r["seed"], r["commit"], r["path"]) for r in rows] == [
        (1, "abc", "runs/E001/run.json"),
        (2, "abc", "runs/E001/seed-2/run.json"),
        (None, "", "runs/E001/seed-3/run.json"),  # unreadable: listed, never skipped
    ]
    assert rows[2]["status"] == "unreadable" and "error" in rows[2]
    assert rows[0]["metrics"] == {"val_acc": 0.5} and rows[0]["dirty"] is False
    assert exp.status(proj, "E001")["runs"] == rows


def test_a_run_made_in_a_worktree_records_exp_branch_commit_and_seed(proj):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    state = runinfo.git_state(wt)
    info = runinfo.finish_run(wt, "E001", cfg={"seed": 7}, state=state, metrics={"val_acc": 0.9})
    assert (info["exp"], info["branch"], info["seed"]) == ("E001", got["branch"], 7)
    assert info["commit"] == git(wt, "rev-parse", "HEAD").strip()
    saved = json.loads((wt / "runs" / "E001" / "run.json").read_text())
    assert saved["exp"] == "E001" and saved["branch"] == got["branch"]
    on_main(proj)
    assert runinfo.run_context(proj) == {"exp": "", "branch": "main"}
    git(wt, "checkout", "-q", "--detach")
    assert runinfo.run_context(wt) == {"exp": "", "branch": ""}
    assert runinfo.run_context(proj / "nowhere") == {"exp": "", "branch": ""}


def test_mlflow_tags_carry_exp_branch_and_commit(proj, fake_mlflow, monkeypatch):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    tags = mlflow_log.exp_tags({}, wt)
    sha = git(wt, "rev-parse", "HEAD").strip()
    assert tags == {"dlnet.exp": "E001", "dlnet.branch": got["branch"], "dlnet.commit": sha}
    assert mlflow_log.exp_tags({}, proj) == {}
    assert mlflow_log.exp_tags({}, proj / "nowhere") == {}
    env = {"DLNET_EXP": "E009", "DLNET_EXP_BRANCH": "dlnet/exp/E009-x"}
    got_env = mlflow_log.exp_tags(env, proj)
    assert got_env["dlnet.exp"] == "E009" and got_env["dlnet.branch"] == "dlnet/exp/E009-x"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    monkeypatch.chdir(wt)
    folder = wt / "track"
    t = mlflow_log.tracker(folder, package=wt)
    assert t._run()
    (run,) = fake_mlflow.runs.values()
    flat = run["tags"]
    assert flat["dlnet.exp"] == "E001" and flat["dlnet.branch"] == got["branch"]
    assert flat["dlnet.commit"] == sha
    mlflow_log._TRACKERS.clear()


# ------------------------------------------------------------------------------------ protect_main


def test_protect_main_setting_defaults_on_and_can_be_turned_off(proj):
    assert exp.protect_main(proj) is True
    exp.set_protect_main(proj, False)
    assert exp.protect_main(proj) is False
    gproject.update_config(proj, {"protect_main": "TRUE"})
    assert exp.protect_main(proj) is True
    gproject.update_config(proj, {"protect_main": "off"})
    assert exp.protect_main(proj) is False
    exp.set_protect_main(proj, True)
    assert exp.protect_main(proj) is True
    assert exp.protect_main(proj / "nowhere") is True  # no project: the safe default


def test_an_agent_session_cannot_commit_on_main_but_a_person_can(proj, monkeypatch):
    on_main(proj)
    (proj / "a.txt").write_text("a")
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    with pytest.raises(GitError, match="protect_main.*main"):
        gcommit.commit(proj, "agent edit", all_files=True)
    with pytest.raises(GitError, match="protect_main"):
        gcommit.backup_commit(proj)
    with pytest.raises(GitError, match="protect_main"):
        gcommit.pull(proj, backup=False)
    monkeypatch.delenv(guard.AGENT_ENV)
    assert gcommit.commit(proj, "person edit", all_files=True)["branch"] == "main"


def test_an_agent_can_commit_on_dev_and_on_an_experiment_branch(proj, monkeypatch):
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    (proj / "a.txt").write_text("a")
    assert gcommit.commit(proj, "on dev", all_files=True)["branch"] == "dev"
    wt = Path(exp.start(proj, "one")["abs_path"])
    (wt / "b.txt").write_text("b")
    assert gcommit.commit(wt, "on exp", all_files=True)["branch"].startswith("dlnet/exp/E001")


def test_protect_main_covers_a_detached_head_at_main_and_can_be_off(proj, monkeypatch):
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    git(proj, "checkout", "-q", "--detach", "main")
    (proj / "a.txt").write_text("a")
    with pytest.raises(GitError, match="detached HEAD at main"):
        gcommit.commit(proj, "x", all_files=True)
    monkeypatch.delenv(guard.AGENT_ENV)  # only a person turns the rule off
    exp.set_protect_main(proj, False)
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    assert gcommit.commit(proj, "x", all_files=True)["message"] == "x"


def test_other_write_paths_are_guarded_too(proj, monkeypatch):
    from dlnet.gitops import branch, resolve, versions

    on_main(proj)
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    for call in (
        lambda: resolve.complete_merge(proj),
        lambda: resolve.resolve_file(proj, "README.md", "mine"),
        lambda: resolve.resolve_hunk(proj, "README.md", 0, "mine"),
        lambda: versions.create_version(proj, "v1", "m"),
        lambda: versions.restore_version(proj, "v1"),
        lambda: versions.release_version(proj, "v1"),
        lambda: branch.delete_branch(proj, "dev"),
        lambda: branch.stash_apply(proj, "stash@{0}"),
    ):
        with pytest.raises(GitError, match="protect_main"):
            call()


def test_push_of_an_experiment_branch_is_refused(proj, tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git(proj, "remote", "add", "origin", str(remote))
    got = exp.start(proj, "one")
    with pytest.raises(GitError, match="never pushed.*dlnet/exp/E001"):
        gcommit.push(got["abs_path"])
    with pytest.raises(GitError, match="never pushed"):
        gcommit.push(proj, branch=got["branch"])
    with pytest.raises(GitError, match="never pushed"):
        gcommit.push(proj, branch="dlnet/archive/E001")
    assert gcommit.push(proj, branch="main", check_first_push=False)["branch"] == "main"


def test_push_of_main_by_an_agent_is_refused(proj, tmp_path, monkeypatch):
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    with pytest.raises(GitError, match="protect_main"):
        gcommit.push(proj, branch="main")


def _session(tmp_path):
    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    store = ChatStore(root)
    return store, store.create().uid


def test_a_chat_on_main_may_only_read(proj, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    store, uid = _session(tmp_path)
    on_main(proj)
    for level in ("approve_safe", "accept_edits", "full"):
        with pytest.raises(ChatError, match="protect_main.*main"):
            runner.start_turn(store, uid, "hi", cwd=proj, permission=level)
    assert store.get(uid).permission == "ask"  # the refused level was not saved
    turn = runner.start_turn(store, uid, "hi", cwd=proj, permission="ask")
    assert turn.wait(30)
    exp.set_protect_main(proj, False)
    assert runner.start_turn(store, uid, "hi", cwd=proj, permission="full").wait(30)


def test_a_chat_on_an_experiment_worktree_may_write_and_carries_the_agent_env(
    proj, tmp_path, monkeypatch
):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    got = exp.start(proj, "one")
    store, uid = _session(tmp_path)
    turn = runner.start_turn(
        store, uid, "hi", cwd=got["abs_path"], permission="accept_edits",
        env=exp.agent_env(proj, "E001"),
    )  # fmt: skip
    assert turn.wait(30)
    (call,) = calls(log)
    assert call["cwd"] == str(Path(got["abs_path"]).resolve())
    assert call["env"]["DLNET_EXP"] == "E001" and call["env"][guard.AGENT_ENV] == "1"


# ------------------------------------------------------------------------------------ CLI


def run_cli(capsys, *argv: str, code: int = 0):
    got = cli.main(list(argv))
    assert got == code
    return capsys.readouterr()


def test_cli_start_list_status_update_json(proj, capsys):
    out = run_cli(capsys, "exp", "start", "Try dropout", "--repo", str(proj), "--json").out
    started = json.loads(out)
    assert started["id"] == "E001" and started["branch"].startswith("dlnet/exp/E001-try-dropout")
    out = run_cli(
        capsys, "exp", "start", "E005", "Again", "--repo", str(proj), "--agent", "agy",
        "--model", "m", "--from", "main", "--json",
    ).out  # fmt: skip
    assert json.loads(out)["agent"] == "agy"
    listing = json.loads(run_cli(capsys, "exp", "list", "--repo", str(proj), "--json").out)
    assert [r["id"] for r in listing["experiments"]] == ["E001", "E005"]
    assert listing["other_worktrees"] == []
    status = json.loads(run_cli(capsys, "exp", "status", "E001", "--repo", str(proj), "--json").out)
    assert status["id"] == "E001" and status["exists"] is True
    upd = json.loads(run_cli(capsys, "exp", "update", "E001", "--repo", str(proj), "--json").out)
    assert upd["ok"] is True


def test_cli_text_output(proj, capsys):
    text = run_cli(capsys, "exp", "start", "Try dropout", "--repo", str(proj)).out
    assert "E001" in text and ".dlnet" in text and "dlnet chat --exp E001" in text
    text = run_cli(capsys, "exp", "list", "--repo", str(proj)).out
    assert "E001" in text and "active" in text
    text = run_cli(capsys, "exp", "status", "E001", "--repo", str(proj)).out
    assert "branch" in text and "dlnet/exp/E001" in text
    assert "up to date" in run_cli(capsys, "exp", "update", "E001", "--repo", str(proj)).out
    empty = run_cli(capsys, "exp", "list", "--repo", str(proj / "configs")).out
    assert "E001" in empty  # a sub folder of the project finds the same registry


def test_cli_list_without_experiments_and_with_old_worktrees(proj, capsys):
    from dlnet.gitops import worktrees

    assert "no experiments" in run_cli(capsys, "exp", "list", "--repo", str(proj)).out
    worktrees.add_worktree(proj, "scratch")
    text = run_cli(capsys, "exp", "list", "--repo", str(proj)).out
    assert "scratch" in text and "not an experiment" in text


def test_cli_update_with_conflicts_exits_1_and_names_them(proj, capsys):
    got = exp.start(proj, "one")
    wt = Path(got["abs_path"])
    (wt / "README.md").write_text("exp\n")
    commit_all(wt, "exp")
    on_main(proj)
    (proj / "README.md").write_text("main\n")
    commit_all(proj, "main")
    cap = run_cli(capsys, "exp", "update", "E001", "--repo", str(proj), code=1)
    assert "README.md" in cap.out and "dlnet git resolve" in cap.out


@pytest.mark.parametrize(
    "argv, message",
    [
        (["exp", "status"], "experiment ID"),
        (["exp", "update"], "experiment ID"),
        (["exp", "status", "E404"], "no experiment worktree E404"),
        (["exp", "start"], "needs a hypothesis"),
        (["exp", "start", "E001", "a", "--agent", "bard"], "invalid choice"),
    ],
)
def test_cli_errors_use_error_ids(proj, capsys, argv, message):
    with pytest.raises((CliError, SystemExit)) as info:
        cli.main([*argv, "--repo", str(proj)])
    assert message in str(info.value) or message in capsys.readouterr().err


def test_cli_error_id_and_exit_code(proj):
    with pytest.raises(CliError) as info:
        cli.main(["exp", "status", "E404", "--repo", str(proj)])
    assert info.value.error_id == "E-EXP"


def test_cli_outside_a_repository(tmp_path):
    with pytest.raises(CliError, match="not a git repository"):
        cli.main(["exp", "list", "--repo", str(tmp_path)])


def test_exp_is_in_the_dashboard_form_schema():
    from dlnet import cli_schema

    row = next(c for c in cli_schema.commands() if c["name"] == "exp")
    assert {"action", "repo", "json", "base", "agent", "model"} <= {
        o["dest"] for o in row["options"]
    }


# ------------------------------------------------------------------------------------ chat --exp


def chat(ws, *argv):
    return cli.main(["chat", "--workspace", str(ws), *argv])


def test_chat_exp_pins_the_agent_to_the_worktree(proj, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    got = exp.start(proj, "one", agent="claude", model="m-exp")
    ws = tmp_path / "ws"
    assert chat(ws, "--message", "hello", "--exp", "E001", "--project", str(proj),
                "--permission", "accept_edits") == 0  # fmt: skip
    (call,) = calls(log)
    assert call["cwd"] == str(Path(got["abs_path"]).resolve())
    assert call["env"]["DLNET_EXP"] == "E001"
    assert "m-exp" in call["argv"]
    assert exp.running_in(proj, "E001") == []  # the claim is released when the turn ends


def test_chat_exp_second_agent_is_read_only(proj, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    exp.start(proj, "one")
    exp.claim_agent(proj, "E001", session="someone-else")
    ws = tmp_path / "ws"
    assert chat(ws, "--message", "hello", "--exp", "E001", "--project", str(proj),
                "--permission", "full") == 0  # fmt: skip
    err = capsys.readouterr().err
    assert "read-only" in err
    (call,) = calls(log)
    assert "--dangerously-skip-permissions" not in call["argv"]
    assert "Edit" not in ",".join(call["argv"])


def test_chat_exp_says_that_the_default_permission_only_reads(proj, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    exp.start(proj, "one")
    ws = tmp_path / "ws"
    assert chat(ws, "--message", "hello", "--exp", "E001", "--project", str(proj)) == 0
    err = capsys.readouterr().err
    assert "the permission `ask` only reads E001" in err and "--permission accept_edits" in err
    (call,) = calls(log)
    assert "Edit" not in ",".join(call["argv"])


def test_chat_exp_errors(proj, tmp_path, capsys):
    ws = tmp_path / "ws"
    assert chat(ws, "--message", "x", "--exp", "E404", "--project", str(proj)) == 2
    assert "no experiment worktree E404" in capsys.readouterr().err
    assert chat(ws, "--message", "x", "--exp", "bad", "--project", str(proj)) == 2
    assert "bad experiment ID" in capsys.readouterr().err


def test_chat_exp_missing_worktree_is_refused(proj, tmp_path, capsys):
    import shutil

    got = exp.start(proj, "one")
    shutil.rmtree(got["abs_path"])
    assert chat(tmp_path / "ws", "--message", "x", "--exp", "E001", "--project", str(proj)) == 2
    assert "folder is missing" in capsys.readouterr().err


# ------------------------------------------------------------------------------------ helpers


def test_paths_and_slugs():
    assert paths.slugify("Wider MLP -- beats the base!!") == "wider-mlp-beats-the-base"
    assert paths.slugify("Ünïcode ✓") == "unicode"
    assert paths.slugify("") == "exp" and paths.slugify("a" * 90) == "a" * 40
    assert paths.branch_name("E012", "x y") == "dlnet/exp/E012-x-y"
    assert paths.exp_id_of_branch("dlnet/exp/E012-x-y") == "E012"
    assert paths.exp_id_of_branch("dlnet/exp/E1000-z") == "E1000"
    for other in ("main", "dlnet/exp/x", "dlnet/archive/E001", "feature/E001-a", ""):
        assert paths.exp_id_of_branch(other) is None
    assert paths.is_experiment_branch("dlnet/exp/E012-x") and not paths.is_experiment_branch("dev")
    assert paths.is_experiment_branch("dlnet/archive/E012")


# ------------------------------------------------------------------------------------ edge cases


def test_a_registered_but_missing_folder_in_git_is_a_clear_error(proj):
    wt = proj / ".dlnet" / "worktrees" / "E001"
    git(proj, "worktree", "add", "-q", "-b", "stale", str(wt), "main")
    import shutil

    shutil.rmtree(wt)  # git still lists it; the registry never knew it
    with pytest.raises(exp.ExpError, match="already registered|missing"):
        exp.start(proj, "x", exp_id="E001")
    assert registry.entries(proj) == {}


def test_a_branch_that_is_not_an_experiment_id_does_not_count(proj):
    git(proj, "branch", "dlnet/exp/oddname", "main")
    assert exp.start(proj, "x")["id"] == "E001"


def test_a_broken_log_on_main_is_reported(proj):
    on_main(proj)
    (proj / "experiments" / "LOG.md").write_text("| not | the table |\n")
    commit_all(proj, "break the log")
    with pytest.raises(exp.ExpError, match="no table"):
        exp.log_rows(proj, "main")


def test_status_without_a_base_branch_and_with_a_broken_log(proj):
    got = exp.start(proj, "x")
    (Path(got["abs_path"]) / "experiments" / "LOG.md").write_text("garbage\n")
    git(proj, "branch", "-m", "main", "trunk")
    st = exp.status(proj, "E001")
    assert st["log"] is None and st["base_tip"] == "" and st["behind"] == 0


def test_update_reports_a_merge_that_fails_without_conflicts(proj):
    exp.start(proj, "x")
    git(proj, "checkout", "-q", "--orphan", "other")
    git(proj, "rm", "-rfq", ".")
    (proj / "x.txt").write_text("unrelated")
    git(proj, "add", "x.txt")
    git(proj, "commit", "-q", "-m", "unrelated root")
    git(proj, "checkout", "-q", "dev")
    git(proj, "branch", "-f", "main", "other")
    with pytest.raises(exp.ExpError, match="unrelated histories"):
        exp.update(proj, "E001")


def test_link_data_without_a_data_folder(tmp_path):
    (tmp_path / "wt").mkdir()
    assert exp_data.link_data(tmp_path / "none", tmp_path / "wt") == 0


def test_the_ancestors_of_this_process_are_not_counted(monkeypatch):
    from dlnet.exp import agents

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        monkeypatch.setattr(os, "getppid", lambda: child.pid)
        assert {os.getpid(), child.pid} <= agents._ancestors()
    finally:
        child.kill()
        child.wait()


def test_idle_shells_and_other_folders_are_not_counted(proj, tmp_path):
    got = exp.start(proj, "x")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shell = subprocess.Popen(["sh", "-c", "sleep 4; true"], cwd=got["abs_path"])
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=elsewhere)
    try:
        import time

        time.sleep(0.3)  # let the shell start its child
        pids = {i["pid"] for i in exp.running_in(proj, "E001")}
        assert shell.pid not in pids and other.pid not in pids
    finally:
        for p in (shell, other):
            p.kill()
            p.wait()


def test_release_of_an_unknown_experiment_is_quiet(proj):
    exp.release_agent(proj, "E999", "nobody")
    assert registry.entries(proj) == {}


def test_guard_defaults_outside_a_project(tmp_path, proj):
    assert guard.default_branch(tmp_path / "nowhere") == "main"
    assert guard.protected_reason(tmp_path) is None  # not a git checkout
    (proj / "d.txt").write_text("d")
    commit_all(proj, "dev moves on")
    git(proj, "checkout", "-q", "--detach", "dev")
    assert guard.protected_reason(proj) is None  # detached, but not at main


def test_guard_hint_for_a_remote_less_push_of_a_non_protected_branch(proj, monkeypatch):
    monkeypatch.setenv(guard.AGENT_ENV, "1")
    with pytest.raises(GitError, match="remote 'origin' is not configured"):
        gcommit.push(proj)  # dev is not protected: the push goes on to the normal checks


def test_chat_exp_claim_failure_is_a_chat_error(proj, tmp_path, monkeypatch, capsys):
    exp.start(proj, "one")

    def gone(*a, **k):
        raise exp.ExpError("the experiment vanished")

    monkeypatch.setattr(exp, "claim_agent", gone)
    code = chat(tmp_path / "ws", "--message", "x", "--exp", "E001", "--project", str(proj))
    assert code == 2 and "the experiment vanished" in capsys.readouterr().err


def test_mlflow_exp_tags_without_a_git_commit(tmp_path):
    env = {"DLNET_EXP": "E003", "DLNET_EXP_BRANCH": "dlnet/exp/E003-x"}
    assert mlflow_log.exp_tags(env, tmp_path) == {
        "dlnet.exp": "E003",
        "dlnet.branch": "dlnet/exp/E003-x",
    }


def test_new_experiment_rejects_a_bad_id(proj):
    with pytest.raises(ValueError, match="bad experiment ID '7'"):
        experiments.new_experiment(proj, "x", exp_id="7")


def test_processes_that_cannot_be_inspected_are_skipped(monkeypatch):
    from dlnet.exp import agents

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(os, "readlink", denied)
    assert agents.scan_processes() == []
