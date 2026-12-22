"""Tests for dlnet.gitops core modules: repo, commit, branch+stash, worktrees (real git on temp repos)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    r = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout


def _init_repo(path: Path, *, with_commit: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", "Test User")
    _git(path, "config", "user.email", "test@example.com")
    if with_commit:
        (path / ".gitignore").write_text(
            ".dlnet/worktree/\ndata/\nruns/\n__pycache__/\n.env\n", encoding="utf-8"
        )
        (path / "README.md").write_text("hello\n", encoding="utf-8")
        _git(path, "add", "-A")
        _git(path, "commit", "-m", "initial")
    return path


def _init_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")
    local = _init_repo(tmp_path / "local")
    _git(local, "remote", "add", "origin", str(bare))
    _git(local, "push", "-u", "origin", "main")
    return local, bare


# ----------------------------------------------------------------------------- repo.py


def test_repo_status_diff_log_and_branches(tmp_path: Path) -> None:
    from dlnet.gitops import repo

    assert not repo.is_repo(tmp_path)
    r = _init_repo(tmp_path / "r")
    assert repo.is_repo(r)
    assert repo.repo_root(r) == r.resolve()

    st = repo.status(r)
    assert st["branch"] == "main"
    assert st["clean"] is True
    assert st["detached"] is False
    assert st["conflicts"] == []
    assert st["merging"] is False

    # Untracked + modified + staged
    (r / "new.txt").write_text("untracked\n", encoding="utf-8")
    (r / "README.md").write_text("hello\nworld\n", encoding="utf-8")
    files = repo.changed_files(r)
    paths = {f["path"] for f in files}
    assert paths == {"new.txt", "README.md"}

    d_unstaged = repo.diff(r, path="README.md")
    assert "+world" in d_unstaged

    _git(r, "add", "README.md")
    d_staged = repo.diff(r, staged=True)
    assert "+world" in d_staged

    _git(r, "commit", "-m", "second")
    _git(r, "tag", "-a", "v1.0", "-m", "release 1")

    d_rev = repo.diff(r, rev="HEAD")
    assert "+world" in d_rev

    log = repo.log_graph(r, limit=10)
    assert len(log) == 2
    assert log[0]["subject"] == "second"
    assert "v1.0" in log[0]["tags"]
    assert "main" in log[0]["branches"]
    assert len(log[0]["parents"]) == 1
    assert log[1]["subject"] == "initial"
    assert log[1]["parents"] == []

    brs = repo.branches(r)
    assert len(brs) == 1
    assert brs[0]["name"] == "main" and brs[0]["current"] is True

    # Detached HEAD
    head_sha = log[1]["hash"]
    _git(r, "checkout", "--detach", head_sha)
    st_det = repo.status(r)
    assert st_det["detached"] is True
    assert st_det["branch"] == "HEAD"


def test_repo_errors_and_remotes(tmp_path: Path) -> None:
    from dlnet.gitops import repo

    with pytest.raises(repo.GitError):
        repo.repo_root(tmp_path)

    local, bare = _init_with_remote(tmp_path)
    rems = repo.remotes(local)
    assert rems["origin"] == str(bare)
    assert repo.has_upstream(local) is True
    assert repo.ahead_behind(local) == (0, 0)


# ----------------------------------------------------------------------------- commit.py


def test_commit_select_files_and_validation(tmp_path: Path) -> None:
    from dlnet.gitops import commit, repo

    r = _init_repo(tmp_path / "r")
    (r / "a.txt").write_text("a\n", encoding="utf-8")
    (r / "b.txt").write_text("b\n", encoding="utf-8")

    with pytest.raises(repo.GitError):
        commit.commit(r, "   ")

    # Nothing staged without files/all_files
    with pytest.raises(repo.GitError):
        commit.commit(r, "empty")

    # Select only a.txt
    res = commit.commit(r, "add a", files=["a.txt"])
    assert res["message"] == "add a"
    assert res["branch"] == "main"
    changed = {f["path"] for f in repo.changed_files(r)}
    assert changed == {"b.txt"}

    # Commit all remaining
    res2 = commit.commit(r, "add b", all_files=True)
    assert res2["message"] == "add b"
    assert repo.status(r)["clean"] is True

    # Commit pre-staged
    (r / "c.txt").write_text("c\n", encoding="utf-8")
    _git(r, "add", "c.txt")
    res3 = commit.commit(r, "add c")
    assert res3["message"] == "add c"


def test_backup_commit(tmp_path: Path) -> None:
    from dlnet.gitops import commit, repo

    r = _init_repo(tmp_path / "r")
    assert commit.backup_commit(r, "pull") is None

    (r / "wip.txt").write_text("work in progress\n", encoding="utf-8")
    b = commit.backup_commit(r, "pull")
    assert b is not None and b["committed"] is True
    assert "backup before pull" in b["message"]
    assert repo.status(r)["clean"] is True


def test_push_safety_behind_force_and_first_push_check(tmp_path: Path) -> None:
    from dlnet.gitops import commit, repo

    local, bare = _init_with_remote(tmp_path)
    peer = tmp_path / "peer"
    _git(tmp_path, "clone", str(bare), str(peer))
    _git(peer, "config", "user.name", "Peer")
    _git(peer, "config", "user.email", "peer@example.com")

    # Peer pushes a new commit so local is behind
    (peer / "peer.txt").write_text("from peer\n", encoding="utf-8")
    _git(peer, "add", "peer.txt")
    _git(peer, "commit", "-m", "peer commit")
    _git(peer, "push", "origin", "main")

    # Local makes a commit too -> diverged / behind
    (local / "local.txt").write_text("from local\n", encoding="utf-8")
    commit.commit(local, "local commit", all_files=True)

    # Normal push MUST refuse when behind
    with pytest.raises(repo.GitError, match="behind"):
        commit.push(local)

    # Force push without typed confirmation MUST refuse
    with pytest.raises(repo.GitError, match="confirmation"):
        commit.push(local, force=True)

    # Wrong typed confirmation MUST refuse
    with pytest.raises(repo.GitError, match="confirmation"):
        commit.push(local, force=True, confirm_force="wrong")

    # Exact typed confirmation succeeds
    pushed = commit.push(local, force=True, confirm_force="force-push:main")
    assert pushed["forced"] is True

    # First push check blocks on secret unless overridden
    fresh = _init_repo(tmp_path / "fresh")
    bare2 = tmp_path / "remote2.git"
    bare2.mkdir()
    _git(bare2, "init", "--bare", "-b", "main")
    _git(fresh, "remote", "add", "origin", str(bare2))
    (fresh / "secret.txt").write_text("token = ghp_1234567890abcdefghij1234567890abcdef\n")
    commit.commit(fresh, "add secret", all_files=True)

    with pytest.raises(repo.GitError, match="project check"):
        commit.push(fresh)

    overridden = commit.push(fresh, override_reason="test fixture only")
    assert overridden["override_reason"] == "test fixture only"
    assert repo.has_upstream(fresh) is True


def test_pull_backup_clean_and_conflict(tmp_path: Path) -> None:
    from dlnet.gitops import commit, repo

    local, bare = _init_with_remote(tmp_path)
    peer = tmp_path / "peer"
    _git(tmp_path, "clone", str(bare), str(peer))
    _git(peer, "config", "user.name", "Peer")
    _git(peer, "config", "user.email", "peer@example.com")

    # Clean pull with backup commit of uncommitted work
    (peer / "other.txt").write_text("peer\n", encoding="utf-8")
    _git(peer, "add", "other.txt")
    _git(peer, "commit", "-m", "peer add")
    _git(peer, "push", "origin", "main")

    (local / "wip.txt").write_text("local wip\n", encoding="utf-8")
    res = commit.pull(local)
    assert res["ok"] is True
    assert res["conflicts"] == []
    assert res["backup"] is not None
    assert (local / "other.txt").read_text() == "peer\n"
    assert (local / "wip.txt").read_text() == "local wip\n"

    # Conflict pull
    (peer / "README.md").write_text("peer line\n", encoding="utf-8")
    _git(peer, "add", "README.md")
    _git(peer, "commit", "-m", "peer edit readme")
    _git(peer, "push", "origin", "main")

    (local / "README.md").write_text("local line\n", encoding="utf-8")
    commit.commit(local, "local edit readme", all_files=True)

    res_conf = commit.pull(local, backup=False)
    assert res_conf["ok"] is False
    assert "README.md" in res_conf["conflicts"]
    assert repo.status(local)["merging"] is True


# ----------------------------------------------------------------------------- branch.py + stash


def test_branch_and_stash_lifecycle(tmp_path: Path) -> None:
    from dlnet.gitops import branch, commit, repo

    r = _init_repo(tmp_path / "r")
    created = branch.create_branch(r, "dev")
    assert created["branch"] == "dev"
    assert repo.current_branch(r) == "dev"

    # Dirty change + stash and switch
    (r / "README.md").write_text("dirty on dev\n", encoding="utf-8")
    sw = branch.switch_branch(r, "main", stash=True)
    assert sw["branch"] == "main"
    assert sw["stashed"] is True
    assert repo.status(r)["clean"] is True

    stashes = branch.stash_list(r)
    assert len(stashes) == 1

    # Switch back and pop stash
    branch.switch_branch(r, "dev")
    branch.stash_apply(r, pop=True)
    assert "dirty on dev" in (r / "README.md").read_text()
    assert branch.stash_list(r) == []

    # Save + drop stash
    branch.stash_save(r, "temp work")
    assert len(branch.stash_list(r)) == 1
    branch.stash_drop(r, "stash@{0}")
    assert branch.stash_list(r) == []

    # Compare branches + delete merged vs unmerged
    (r / "feat.txt").write_text("feat\n", encoding="utf-8")
    commit.commit(r, "feat commit", all_files=True)
    cmp = branch.compare_branches(r, "main", "dev")
    assert cmp["ahead"] == 1 and cmp["behind"] == 0
    assert "feat.txt" in cmp["files"]

    branch.switch_branch(r, "main")
    with pytest.raises(repo.GitError):
        branch.delete_branch(r, "dev")  # unmerged refused

    _git(r, "merge", "dev")
    deleted = branch.delete_branch(r, "dev")
    assert deleted["deleted"] == "dev"
    assert [b["name"] for b in branch.list_branches(r)] == ["main"]


# ----------------------------------------------------------------------------- worktrees.py


def test_worktrees_add_list_newer_notice_and_remove(tmp_path: Path) -> None:
    from dlnet.gitops import repo, worktrees

    r = _init_repo(tmp_path / "r")
    # Remove .dlnet/worktree/ from .gitignore to verify add_worktree adds it
    (r / ".gitignore").write_text("data/\n", encoding="utf-8")

    with pytest.raises(repo.GitError):
        worktrees.add_worktree(r, "../escape")

    added = worktrees.add_worktree(r, "exp1", branch="exp-one")
    wt_path = Path(added["path"])
    assert wt_path == (r / ".dlnet" / "worktree" / "exp1").resolve()
    assert wt_path.is_dir()
    assert ".dlnet/worktree/" in (r / ".gitignore").read_text()
    assert added["branch"] == "exp-one"

    # Dirty edit in exp1 triggers "newer edits elsewhere" on main
    (wt_path / "README.md").write_text("newer edit in worktree\n", encoding="utf-8")
    wts = worktrees.list_worktrees(r)
    assert len(wts) == 2
    main_wt = next(w for w in wts if w["is_main"])
    exp_wt = next(w for w in wts if not w["is_main"])
    assert exp_wt["dirty"] is True
    assert main_wt["newer_edits_elsewhere"] is True

    # Cannot remove main worktree
    with pytest.raises(repo.GitError):
        worktrees.remove_worktree(r, str(r))

    # Remove exp1 (force because it has dirty edits)
    removed = worktrees.remove_worktree(r, "exp1", force=True)
    assert removed["removed"] == str(wt_path)
    assert len(worktrees.list_worktrees(r)) == 1


def test_core_edge_cases_for_repo_commit_branch_and_worktrees(tmp_path: Path) -> None:
    from dlnet.gitops import branch, commit, repo, worktrees

    # Non-existent path -> is_repo False
    assert repo.is_repo(tmp_path / "does-not-exist") is False

    # Unborn repo -> log_graph returns []
    unborn = _init_repo(tmp_path / "unborn", with_commit=False)
    assert repo.log_graph(unborn, all_refs=False) == []

    # Rename detection in changed_files + log_graph(all_refs=False)
    r = _init_repo(tmp_path / "r")
    _git(r, "mv", "README.md", "README_NEW.md")
    files = repo.changed_files(r)
    assert any(f["path"] == "README_NEW.md" for f in files)
    commit.commit(r, "rename readme")
    assert len(repo.log_graph(r, all_refs=False)) == 2

    # Push errors: detached HEAD and missing remote
    sha = repo.log_graph(r)[0]["hash"]
    _git(r, "checkout", "--detach", sha)
    with pytest.raises(repo.GitError, match="detached HEAD"):
        commit.push(r)
    _git(r, "checkout", "main")
    with pytest.raises(repo.GitError, match="not configured"):
        commit.push(r, remote="nope")

    # Pull error when merge fails without conflicts (unknown remote branch)
    local, _ = _init_with_remote(tmp_path)
    with pytest.raises(repo.GitError):
        commit.pull(local, branch="nonexistent-branch", backup=False)

    # Branch create with start_point and checkout=False; stash_save without untracked/message
    b = branch.create_branch(r, "from-head", start_point="HEAD", checkout=False)
    assert b["checked_out"] is False and b["current"] == "main"
    (r / "README_NEW.md").write_text("modified\n", encoding="utf-8")
    branch.stash_save(r, include_untracked=False)
    branch.stash_drop(r)

    # Worktrees: existing branch, base=, detached worktree, deleted tracked file + multiple mtimes
    wt_existing = worktrees.add_worktree(r, "wt-existing", branch="from-head")
    assert wt_existing["branch"] == "from-head"
    wt_base = worktrees.add_worktree(r, "wt-base", branch="new-from-base", base="main")
    assert wt_base["branch"] == "new-from-base"
    det_dir = r / ".dlnet" / "worktree" / "wt-det"
    _git(r, "worktree", "add", "--detach", str(det_dir), "HEAD")

    # Create two dirty files with different mtimes and delete one tracked file in wt-base
    wb = Path(wt_base["path"])
    f1 = wb / "a.txt"
    f2 = wb / "b.txt"
    f1.write_text("1\n", encoding="utf-8")
    f2.write_text("2\n", encoding="utf-8")
    os.utime(f1, (1000, 1000))
    os.utime(f2, (2000, 2000))
    (wb / "README_NEW.md").unlink()

    wts = worktrees.list_worktrees(r)
    assert any(w["detached"] for w in wts)
    wb_entry = next(w for w in wts if w["path"] == str(wb.resolve()))
    assert wb_entry["latest_mtime"] == 2000.0
    assert worktrees._parse_porcelain("") == []
    assert worktrees._parse_porcelain("worktree /tmp/x\nHEAD abc\nlocked\n")[0]["head"] == "abc"
