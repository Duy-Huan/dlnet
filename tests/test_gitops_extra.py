"""Tests for dlnet.gitops: resolve (conflict matrix), versions, check, github (fake_bins), project."""

from __future__ import annotations

import json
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


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", "Test User")
    _git(path, "config", "user.email", "test@example.com")
    (path / ".gitignore").write_text(
        ".dlnet/worktree/\ndata/\nruns/\n__pycache__/\n.env\n", encoding="utf-8"
    )
    (path / "doc.txt").write_text(
        "line1\nline2\nline3\nline4\nline5\nline6\nline7\n", encoding="utf-8"
    )
    _git(path, "add", "-A")
    _git(path, "commit", "-m", "base")
    return path


def _make_conflict_repo(tmp_path: Path, *, multi_hunk: bool = False) -> Path:
    r = _init_repo(tmp_path / "conf")
    _git(r, "checkout", "-b", "feature")
    if multi_hunk:
        (r / "doc.txt").write_text(
            "THEIRS1\nline2\nline3\nline4\nline5\nline6\nTHEIRS7\n", encoding="utf-8"
        )
    else:
        (r / "doc.txt").write_text(
            "line1\nTHEIRS2\nline3\nline4\nline5\nline6\nline7\n", encoding="utf-8"
        )
    _git(r, "add", "doc.txt")
    _git(r, "commit", "-m", "feature edit")

    _git(r, "checkout", "main")
    if multi_hunk:
        (r / "doc.txt").write_text(
            "MINE1\nline2\nline3\nline4\nline5\nline6\nMINE7\n", encoding="utf-8"
        )
    else:
        (r / "doc.txt").write_text(
            "line1\nMINE2\nline3\nline4\nline5\nline6\nline7\n", encoding="utf-8"
        )
    _git(r, "add", "doc.txt")
    _git(r, "commit", "-m", "main edit")

    # Trigger merge conflict
    subprocess.run(
        ["git", "merge", "--no-edit", "feature"], cwd=str(r), capture_output=True, check=False
    )
    return r


# ----------------------------------------------------------------------------- resolve.py (matrix)


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("mine", "line1\nMINE2\nline3\nline4\nline5\nline6\nline7\n"),
        ("theirs", "line1\nTHEIRS2\nline3\nline4\nline5\nline6\nline7\n"),
        ("both", "line1\nMINE2\nTHEIRS2\nline3\nline4\nline5\nline6\nline7\n"),
        ("both-reversed", "line1\nTHEIRS2\nMINE2\nline3\nline4\nline5\nline6\nline7\n"),
    ],
)
def test_resolve_single_hunk_matrix(tmp_path: Path, choice: str, expected: str) -> None:
    from dlnet.gitops import repo, resolve

    r = _make_conflict_repo(tmp_path, multi_hunk=False)
    assert resolve.list_conflicts(r) == ["doc.txt"]
    hunks = resolve.file_hunks(r, "doc.txt")
    assert len(hunks) == 1
    assert hunks[0]["ours"] == "MINE2\n"
    assert hunks[0]["theirs"] == "THEIRS2\n"

    # Nothing merged until chosen
    with pytest.raises(repo.GitError, match="unresolved"):
        resolve.complete_merge(r)

    res = resolve.resolve_file(r, "doc.txt", choice)
    assert res["staged"] is True
    assert res["remaining_hunks"] == 0
    assert (r / "doc.txt").read_text(encoding="utf-8") == expected
    # Still in merge state until complete_merge is called
    assert repo.status(r)["merging"] is True

    done = resolve.complete_merge(r, message=f"resolved with {choice}")
    assert done["committed"] is True
    assert repo.status(r)["merging"] is False
    assert resolve.list_conflicts(r) == []


def test_resolve_multi_hunk_step_by_step_and_errors(tmp_path: Path) -> None:
    from dlnet.gitops import repo, resolve

    r = _make_conflict_repo(tmp_path, multi_hunk=True)
    hunks = resolve.file_hunks(r, "doc.txt")
    assert len(hunks) == 2

    # Invalid choice and invalid index
    with pytest.raises(ValueError):
        resolve.resolve_hunk(r, "doc.txt", 0, "invalid")
    with pytest.raises(IndexError):
        resolve.resolve_hunk(r, "doc.txt", 5, "mine")

    # Resolve first hunk only: file stays unstaged, second hunk remains
    step1 = resolve.resolve_hunk(r, "doc.txt", 0, "mine")
    assert step1["remaining_hunks"] == 1
    assert step1["staged"] is False
    assert "MINE1\n" in (r / "doc.txt").read_text()
    assert "<<<<<<<" in (r / "doc.txt").read_text()

    # Resolve remaining hunk (now index 0) with both-reversed
    step2 = resolve.resolve_hunk(r, "doc.txt", 0, "both-reversed")
    assert step2["remaining_hunks"] == 0
    assert step2["staged"] is True
    assert (
        r / "doc.txt"
    ).read_text() == "MINE1\nline2\nline3\nline4\nline5\nline6\nTHEIRS7\nMINE7\n"

    resolve.complete_merge(r)
    # Not merging anymore -> complete_merge refuses
    with pytest.raises(repo.GitError, match="merge"):
        resolve.complete_merge(r)


# ----------------------------------------------------------------------------- versions.py


def test_versions_create_list_restore_and_release(tmp_path: Path, fake_bins) -> None:
    from dlnet.gitops import repo, versions

    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    r = _init_repo(tmp_path / "r")
    _git(r, "remote", "add", "origin", str(bare))
    _git(r, "push", "-u", "origin", "main")

    v1 = versions.create_version(r, "v1.0", "first milestone")
    assert v1["tag"] == "v1.0"

    # Make new commits and an extra file
    (r / "doc.txt").write_text("changed\n", encoding="utf-8")
    (r / "extra.txt").write_text("added later\n", encoding="utf-8")
    _git(r, "add", "-A")
    _git(r, "commit", "-m", "v2 work")
    versions.create_version(r, "v2.0", "second milestone")

    listed = versions.list_versions(r)
    assert {v["tag"] for v in listed} == {"v1.0", "v2.0"}

    # Dirty worktree before restore -> backup commit created, history preserved
    (r / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    before_count = len(repo.log_graph(r, limit=50))
    restored = versions.restore_version(r, "v1.0")
    assert restored["backup"] is not None
    assert (r / "doc.txt").read_text() == "line1\nline2\nline3\nline4\nline5\nline6\nline7\n"
    assert not (r / "extra.txt").exists()
    # History grew (backup commit + restore commit), never rewritten
    assert len(repo.log_graph(r, limit=50)) == before_count + 2

    # Missing tag fails
    with pytest.raises(repo.GitError):
        versions.restore_version(r, "v9.9")

    # Release via fake gh
    fake_bins.script(
        "gh", stdout="https://github.com/user/demo/releases/tag/v1.0\n", args=["release", "create"]
    )
    rel = versions.release_version(r, "v1.0", title="Release 1.0", notes="Initial")
    assert rel["tag"] == "v1.0"
    calls = fake_bins.calls("gh")
    assert any("release" in c and "create" in c and "v1.0" in c for c in calls)


# ----------------------------------------------------------------------------- check.py


def test_check_project_secrets_size_data_and_gitignore(tmp_path: Path) -> None:
    from dlnet.gitops import check

    r = _init_repo(tmp_path / "r")
    clean = check.check_project(r)
    assert clean["ok"] is True
    assert clean["errors"] == []
    assert clean["warnings"] == []

    # Plant secret, oversized file, large file, misplaced data, and strip .gitignore
    (r / ".gitignore").write_text("", encoding="utf-8")
    (r / "keys.py").write_text("KEY = 'AKIAIOSFODNN7EXAMPLE'\n", encoding="utf-8")
    (r / "huge.bin").write_bytes(b"x" * 2048)
    (r / "med.txt").write_bytes(b"y" * 1200)
    (r / "cube.mat").write_bytes(b"MAT")

    rep = check.check_project(r, max_bytes=1500, warn_bytes=1000)
    assert rep["ok"] is False
    err_kinds = {e["kind"] for e in rep["errors"]}
    warn_kinds = {w["kind"] for w in rep["warnings"]}
    assert "secret" in err_kinds
    assert "too_large" in err_kinds
    assert "large_file" in warn_kinds
    assert "misplaced_data" in warn_kinds
    assert "missing_gitignore" in warn_kinds
    assert rep["lfs_hints"]

    # When .gitattributes tracks *.mat via LFS, misplaced_data warning disappears for cube.mat
    (r / ".gitattributes").write_text(
        "*.mat filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8"
    )
    rep2 = check.check_project(r, max_bytes=1500, warn_bytes=1000)
    misplaced_paths = [w["path"] for w in rep2["warnings"] if w["kind"] == "misplaced_data"]
    assert "cube.mat" not in misplaced_paths


# ----------------------------------------------------------------------------- github.py (fake_bins)


def test_github_wrapper_and_safety_guards(tmp_path: Path, fake_bins) -> None:
    from dlnet.gitops import github

    r = _init_repo(tmp_path / "r")

    # auth status: authenticated
    fake_bins.script(
        "gh",
        stdout="github.com\n  Logged in to github.com account alice (keyring)\n",
        args=["auth", "status"],
    )
    auth = github.auth_status(r)
    assert auth["authenticated"] is True
    assert auth["account"] == "alice"

    # auth status: not logged in
    fake_bins.script(
        "gh", stderr="You are not logged into any GitHub hosts.", code=1, args=["auth", "status"]
    )
    auth2 = github.auth_status(r)
    assert auth2["authenticated"] is False
    assert auth2["account"] is None

    # create_repo: public by default per owner decision
    fake_bins.script("gh", stdout="https://github.com/alice/proj\n", args=["repo", "create"])
    c_pub = github.create_repo(r, "proj", description="demo")
    assert c_pub["visibility"] == "public"
    last_call = fake_bins.calls("gh")[-1]
    assert "--public" in last_call and "--private" not in last_call

    # create_repo: --private option
    c_priv = github.create_repo(r, "priv-proj", private=True, push=True)
    assert c_priv["visibility"] == "private"
    last_call = fake_bins.calls("gh")[-1]
    assert "--private" in last_call and "--push" in last_call

    # check_visibility
    view_payload = {
        "nameWithOwner": "alice/proj",
        "visibility": "PUBLIC",
        "isPrivate": False,
        "url": "https://github.com/alice/proj",
        "forkCount": 2,
        "defaultBranchRef": {"name": "main"},
    }
    fake_bins.script("gh", stdout=json.dumps(view_payload), args=["repo", "view"])
    vis = github.check_visibility(r)
    assert vis["repo"] == "alice/proj"
    assert vis["visibility"] == "public"
    assert vis["fork_count"] == 2

    # set_visibility: refuses without explicit confirm=True
    with pytest.raises(github.GhError, match="explicit confirmation"):
        github.set_visibility(r, "private")
    with pytest.raises(ValueError):
        github.set_visibility(r, "internal", confirm=True)

    fake_bins.script("gh", stdout="", args=["repo", "edit"])
    changed = github.set_visibility(r, "private", confirm=True)
    assert changed["visibility"] == "private" and changed["changed"] is True

    # delete_repo: requires typed confirmation matching owner/repo
    with pytest.raises(github.GhError, match="confirmation"):
        github.delete_repo("alice/proj")
    with pytest.raises(github.GhError, match="confirmation"):
        github.delete_repo("alice/proj", confirm_delete="alice/other")

    fake_bins.script("gh", stdout="Deleted repository alice/proj\n", args=["repo", "delete"])
    deleted = github.delete_repo("alice/proj", confirm_delete="alice/proj")
    assert deleted["deleted"] is True

    # issues, prs, releases (read-only list)
    fake_bins.script(
        "gh", stdout=json.dumps([{"number": 1, "title": "bug"}]), args=["issue", "list"]
    )
    assert github.list_issues(r)[0]["number"] == 1

    fake_bins.script("gh", stdout=json.dumps([{"number": 2, "title": "feat"}]), args=["pr", "list"])
    assert github.list_prs(r)[0]["number"] == 2

    fake_bins.script("gh", stdout=json.dumps([{"tagName": "v1.0"}]), args=["release", "list"])
    assert github.list_releases(r)[0]["tagName"] == "v1.0"


# ----------------------------------------------------------------------------- project.py


def test_project_new_open_list_and_config(tmp_path: Path, monkeypatch) -> None:
    from dlnet.gitops import project, repo

    reg = tmp_path / "projects.json"
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(reg))

    pdir = tmp_path / "my-proj"
    created = project.new_project(pdir, name="my-proj")
    assert created["name"] == "my-proj"
    assert (pdir / "dlnet.project.yaml").is_file()
    assert (pdir / "AGENTS.md").is_file()
    assert (pdir / ".agents" / "README.md").is_file()
    assert ".dlnet/worktree/" in (pdir / ".gitignore").read_text()
    assert (pdir / ".gitattributes").is_file()
    assert repo.current_branch(pdir) == "dev"

    cfg = project.read_config(pdir)
    assert cfg["name"] == "my-proj"
    assert cfg["default_branch"] == "main"

    updated = project.update_config(pdir, {"main_example": "hsi/indian_pines"})
    assert updated["main_example"] == "hsi/indian_pines"
    assert project.read_config(pdir)["main_example"] == "hsi/indian_pines"

    opened = project.open_project(pdir)
    assert opened["name"] == "my-proj"
    assert opened["git"]["branch"] == "dev"

    listed = project.list_projects()
    assert len(listed) == 1
    assert listed[0]["name"] == "my-proj"
    assert listed[0]["exists"] is True


def test_extra_edge_cases_for_resolve_versions_check_github_and_project(
    tmp_path: Path, monkeypatch, fake_bins
) -> None:
    from dlnet.gitops import check, github, project, repo, resolve, versions

    # resolve: diff3 markers, unclosed marker, path traversal, invalid choice on resolve_file, 0-hunk file
    diff3_text = (
        "top\n<<<<<<< HEAD\nours\n||||||| base\nbase_line\n=======\ntheirs\n>>>>>>> feat\nbottom\n"
    )
    hunks = resolve.parse_hunks(diff3_text)
    assert len(hunks) == 1 and hunks[0]["ours"] == "ours\n" and hunks[0]["theirs"] == "theirs\n"
    assert resolve.parse_hunks("<<<<<<< HEAD\nunclosed\n") == []

    r = _init_repo(tmp_path / "r")
    with pytest.raises(repo.GitError, match="outside"):
        resolve.file_hunks(r, "../escape.txt")
    with pytest.raises(ValueError):
        resolve.resolve_file(r, "doc.txt", "bogus")
    no_hunk = resolve.resolve_file(r, "doc.txt", "mine")
    assert no_hunk["resolved_hunks"] == 0 and no_hunk["staged"] is True

    # versions: empty tag, invalid tag, missing tag on release, release with push_tag=False
    with pytest.raises(repo.GitError, match="empty"):
        versions.create_version(r, "   ")
    with pytest.raises(repo.GitError, match="invalid"):
        versions.create_version(r, "bad..tag")
    with pytest.raises(repo.GitError, match="does not exist"):
        versions.release_version(r, "v999")
    versions.create_version(r, "v1.0")
    fake_bins.script("gh", stdout="ok\n", args=["release", "create"])
    rel = versions.release_version(r, "v1.0", push_tag=False)
    assert rel["pushed_tag"] is False

    # check: .gitattributes comments + non-lfs, binary file with NUL, deleted tracked file, > SECRET_SCAN_MAX_BYTES
    (r / ".gitattributes").write_text(
        "# comment\n\n*.txt text\n*.mat filter=lfs\n", encoding="utf-8"
    )
    (r / "bin.dat").write_bytes(b"\x00\x01\x02AKIAIOSFODNN7EXAMPLE")
    (r / "doc.txt").unlink()  # tracked in index, missing on disk
    (r / "bigtext.txt").write_text("a" * 200, encoding="utf-8")
    monkeypatch.setattr(check, "SECRET_SCAN_MAX_BYTES", 50)
    rep = check.check_project(r)
    assert rep["ok"] is True

    # github: non-zero exit with check=True raises GhError
    fake_bins.script("gh", stderr="boom", code=1, args=["repo", "view"])
    with pytest.raises(github.GhError, match="boom"):
        github.repo_info(r)

    # project: default registry_path, yaml comments/unquoted, missing config, missing dir, git_init=False, pre-set git identity
    monkeypatch.delenv("DLNET_PROJECTS_FILE", raising=False)
    assert project.registry_path().name == "projects.json"
    assert project.read_config(tmp_path / "empty") == {}
    with pytest.raises(repo.GitError):
        project.update_config(tmp_path / "nope", {"a": "b"})
    with pytest.raises(repo.GitError):
        project.open_project(tmp_path / "nope")

    reg = tmp_path / "reg.json"
    no_git = project.new_project(tmp_path / "nogit", git_init=False, registry=reg)
    assert no_git["branch"] == ""
    (Path(no_git["path"]) / project.CONFIG_FILE).write_text(
        "# comment\n\nplain: unquoted_value\n", encoding="utf-8"
    )
    assert project.read_config(no_git["path"])["plain"] == "unquoted_value"

    # _ensure_git_identity when user.name and user.email are already set
    project._ensure_git_identity(r)


def test_github_missing_binary_raises_gh_error(tmp_path: Path) -> None:
    """Without fake_bins, conftest's guard makes `gh` unreachable -> FileNotFoundError -> GhError."""
    from dlnet.gitops import github

    with pytest.raises(github.GhError, match="not installed"):
        github.run_gh(["auth", "status"], cwd=tmp_path)
