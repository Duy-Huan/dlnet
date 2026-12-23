"""The service layer under the Projects pages (`dlnet/projects_service.py`): real `git` on temporary
repositories, a scripted `gh` (fake_bins). The safety rules live in gitops; these tests check that the
service never loosens them (no force push, typed confirmations, registered projects only)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dlnet import projects_service as ps
from dlnet.service import ServiceError


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))


BODY = "one\ntwo\nthree\n" + "pad\n" * 12 + "six\nseven\neight\n"  # two edits far apart = two hunks


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


@pytest.fixture
def proj(tmp_path):
    res = ps.new_project({"name": "demo", "folder": str(tmp_path / "work")})
    path = res["project"]["path"]
    (Path(path) / "a.txt").write_text(BODY)
    git(path, "add", "-A")
    git(path, "commit", "-m", "add a")
    return path


def bare_remote(tmp_path, proj_path):
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(remote)], check=True, capture_output=True
    )
    git(proj_path, "remote", "add", "origin", str(remote))
    return remote


# ------------------------------------------------------------------------------------ new project


def test_new_project_defaults_register_and_list(tmp_path):
    res = ps.new_project({"name": "demo", "folder": str(tmp_path)})
    p = Path(res["project"]["path"])
    assert res["project"]["branch"] == "dev" and res["github_error"] is None
    for f in (
        "dlnet.project.yaml",
        "AGENTS.md",
        ".agents/README.md",
        ".gitattributes",
        ".gitignore",
    ):
        assert (p / f).exists(), f
    assert git(p, "branch", "--list", "main").strip().endswith("main")
    rows = ps.list_projects()["projects"]
    assert [r["name"] for r in rows] == ["demo"] and rows[0]["branch"] == "dev"
    assert rows[0]["github"] == "" and rows[0]["state"] == "up_to_date"


def test_new_project_options_and_templates(tmp_path):
    res = ps.new_project({"name": "hsi1", "folder": str(tmp_path), "template": "hsi",
                          "agent_memory": False, "lfs": False})  # fmt: skip
    p = Path(res["project"]["path"])
    assert not (p / "AGENTS.md").exists() and not (p / ".agents").exists()
    assert not (p / ".gitattributes").exists()
    assert "hsi" in (p / "README.md").read_text().lower()
    assert "README.md" in git(p, "ls-files")
    bare = ps.new_project({"name": "nogit", "folder": str(tmp_path), "git": False})
    assert not (Path(bare["project"]["path"]) / ".git").exists()
    assert bare["project"]["branch"] == ""
    assert ps.list_projects()["projects"][0]["state"] == "no_git"


def test_new_project_validation(tmp_path):
    for bad in ({"name": "", "folder": str(tmp_path)}, {"name": "a/b", "folder": str(tmp_path)},
                {"name": "ok", "folder": ""}, {"name": "ok", "folder": str(tmp_path), "template": "zzz"},
                {"name": "ok", "folder": str(tmp_path), "github": "internal"}):  # fmt: skip
        with pytest.raises(ServiceError):
            ps.new_project(bad)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(ServiceError, match="not empty"):
        ps.new_project({"name": "full", "folder": str(tmp_path)})
    (tmp_path / "empty_dir").mkdir()
    ps.new_project({"name": "empty_dir", "folder": str(tmp_path)})  # an empty folder is fine
    for vis in ("public", "private"):
        with pytest.raises(ServiceError, match=vis):  # the confirmation must name the visibility
            ps.new_project({"name": "g", "folder": str(tmp_path), "github": vis,
                            "confirm_visibility": "private" if vis == "public" else "public"})  # fmt: skip
    with pytest.raises(ServiceError, match="git"):
        ps.new_project({"name": "g", "folder": str(tmp_path), "git": False, "github": "public",
                        "confirm_visibility": "public"})  # fmt: skip
    assert not (tmp_path / "g").exists()  # nothing was created by a refused request


def test_new_project_creates_the_github_repository_only_after_confirmation(tmp_path, fake_bins):
    fake_bins.script("gh", stdout="https://github.com/me/pub\n", args=["repo", "create"])
    res = ps.new_project({"name": "pub", "folder": str(tmp_path), "github": "public",
                          "confirm_visibility": "public"})  # fmt: skip
    call = fake_bins.calls("gh")[-1]
    assert "--public" in call and "--push" in call and res["github"]["visibility"] == "public"
    ps.new_project({"name": "priv", "folder": str(tmp_path), "github": "private",
                    "confirm_visibility": "private"})  # fmt: skip
    assert "--private" in fake_bins.calls("gh")[-1]


def test_new_project_keeps_the_folder_when_github_fails(tmp_path, fake_bins):
    fake_bins.script("gh", stderr="not logged in", code=1, args=["repo", "create"])
    res = ps.new_project({"name": "kept", "folder": str(tmp_path), "github": "private",
                          "confirm_visibility": "private"})  # fmt: skip
    assert "not logged in" in res["github_error"] and (tmp_path / "kept" / ".git").exists()


# ------------------------------------------------------------------------------ registry, open


def test_only_registered_projects_are_served(tmp_path, proj):
    with pytest.raises(ServiceError, match="not a registered"):
        ps.git_state(str(tmp_path))
    with pytest.raises(ServiceError):
        ps.git_state("")
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-b", "main")
    git(
        other, "-c", "user.name=x", "-c", "user.email=x@y", "commit", "--allow-empty", "-qm", "init"
    )
    with pytest.raises(ServiceError, match="not a registered"):
        ps.git_state(str(other))
    res = ps.open_project({"path": str(other)})  # opening is the explicit way to register
    assert (
        res["project"]["path"] == str(other.resolve())
        and ps.git_state(str(other))["branch"] == "main"
    )
    with pytest.raises(ServiceError, match="not a folder"):
        ps.open_project({"path": str(tmp_path / "missing")})
    with pytest.raises(ServiceError):
        ps.open_project({})


def test_list_shows_github_link_and_missing_folders(tmp_path, proj):
    git(proj, "remote", "add", "origin", "git@github.com:me/demo.git")
    row = ps.list_projects()["projects"][0]
    assert row["github"] == "me/demo" and row["github_url"] == "https://github.com/me/demo"
    git(proj, "remote", "set-url", "origin", "https://github.com/me/demo2.git")
    assert ps.list_projects()["projects"][0]["github"] == "me/demo2"
    git(proj, "remote", "set-url", "origin", "https://gitlab.com/me/x.git")
    assert ps.list_projects()["projects"][0]["github"] == ""
    (Path(proj) / "b.txt").write_text("b")
    row = ps.list_projects()["projects"][0]
    assert row["changed_count"] == 1 and row["state"] == "up_to_date"
    import shutil

    shutil.rmtree(proj)
    assert ps.list_projects()["projects"][0]["state"] == "missing"


def test_list_state_ahead_and_behind(tmp_path, proj):
    bare_remote(tmp_path, proj)
    ps.push({"path": proj, "override_reason": "test"})
    assert ps.list_projects()["projects"][0]["state"] == "up_to_date"
    (Path(proj) / "c.txt").write_text("c")
    ps.commit({"path": proj, "message": "c", "files": ["c.txt"]})
    row = ps.list_projects()["projects"][0]
    assert row["state"] == "ahead" and row["ahead"] == 1
    other = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(tmp_path / "remote.git"), str(other)], check=True)
    git(other, "config", "user.email", "x@y")
    git(other, "config", "user.name", "x")
    git(other, "checkout", "-q", "dev")
    (other / "d.txt").write_text("d")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "d")
    git(other, "push", "-q", "origin", "dev")
    git(proj, "fetch", "-q")
    assert ps.list_projects()["projects"][0]["state"] == "diverged"
    git(proj, "reset", "-q", "--hard", "HEAD~1")
    assert ps.list_projects()["projects"][0]["state"] == "behind"


# ------------------------------------------------------------------------------------ the graph


def _c(h, *parents):
    return {"hash": h, "parents": list(parents)}


def test_graph_lanes_linear_branch_and_merge():
    rows = ps.graph_lanes([_c("a", "b"), _c("b", "c"), _c("c")])
    assert [r["col"] for r in rows] == [0, 0, 0] and all(r["lanes"] == 1 for r in rows)
    assert rows[0]["out"] == [0] and rows[1]["into"] == [0] and rows[2]["out"] == []
    # m merges f (feature) into main: m(a, f); f(a); a
    rows = ps.graph_lanes([_c("m", "a", "f"), _c("f", "a"), _c("a")])
    assert rows[0]["col"] == 0 and rows[0]["out"] == [0, 1]
    assert rows[1]["col"] == 1 and rows[1]["through"] == [0] and rows[1]["out"] == [0]
    assert rows[2]["col"] == 0 and rows[2]["into"] == [0]
    assert max(r["lanes"] for r in rows) == 2
    # a lane wanted by two children ends at its commit: x(a), y(a), a
    rows = ps.graph_lanes([_c("x", "a"), _c("y", "a"), _c("a")])
    assert rows[1]["col"] == 1 and rows[1]["out"] == [0]
    assert rows[2]["into"] == [0]
    # a commit whose parent is cut off by the limit keeps its lane open to the bottom
    rows = ps.graph_lanes([_c("t", "gone")])
    assert rows[0]["out"] == [0]
    assert ps.graph_lanes([]) == []
    # an octopus-style second parent that already has a lane joins it instead of opening another
    rows = ps.graph_lanes([_c("m", "a", "b"), _c("b", "a"), _c("a")])
    assert rows[1]["col"] == 1
    # a new tip reuses a lane freed by a root commit instead of widening the graph: a(r), r, z
    rows = ps.graph_lanes([_c("a", "r"), _c("r"), _c("z")])
    assert [r["col"] for r in rows] == [0, 0, 0] and rows[2]["lanes"] == 1 and rows[2]["into"] == []


def test_git_state_has_graph_versions_stash_and_the_uncommitted_row(proj):
    git(proj, "tag", "-a", "v1.0", "-m", "first")
    (Path(proj) / "a.txt").write_text("changed\n")
    (Path(proj) / "new.txt").write_text("new\n")
    st = ps.git_state(proj)
    assert st["branch"] == "dev" and st["uncommitted"] == 2 and st["remotes"] == {}
    assert [c["subject"] for c in st["log"]][:2] == ["add a", "Initial commit for demo"]
    assert st["log"][0]["tags"] == ["v1.0"] and "dev" in st["log"][0]["branches"]
    assert {"main", "dev"} == {b["name"] for b in st["branches"]}
    assert st["versions"][0]["tag"] == "v1.0" and st["stashes"] == []
    assert st["lane_count"] == 1 and {"hash", "col", "into", "through", "out"} <= set(st["log"][0])
    assert {f["path"] for f in st["changed"]} == {"a.txt", "new.txt"}
    assert ps.git_state(proj, limit=1)["log"][0]["short"] == st["log"][0]["short"]
    assert len(ps.git_state(proj, limit=1)["log"]) == 1


def test_commit_files_lists_what_a_commit_changed(proj):
    sha = git(proj, "rev-parse", "HEAD").strip()
    res = ps.commit_files(proj, sha)
    assert res["files"] == [{"status": "A", "path": "a.txt"}]
    assert "+one" in res["diff"]
    with pytest.raises(ServiceError):
        ps.commit_files(proj, "")
    with pytest.raises(ServiceError, match="E-GITOPS|unknown revision|bad"):
        ps.commit_files(proj, "not-a-rev")
    with pytest.raises(ServiceError):
        ps.commit_files(proj, "--output=/tmp/x")  # an option is never a revision


# --------------------------------------------------------------------------------- diff / revert


def edit_two_places(proj):
    text = (Path(proj) / "a.txt").read_text().replace("one", "ONE").replace("eight", "EIGHT")
    (Path(proj) / "a.txt").write_text(text)


def test_file_diff_splits_hunks(proj):
    edit_two_places(proj)
    d = ps.file_diff(proj, "a.txt")
    assert len(d["hunks"]) == 2 and d["revertable"] and not d["binary"]
    assert d["hunks"][0]["header"].startswith("@@") and "+ONE" in d["hunks"][0]["lines"]
    assert [h["index"] for h in d["hunks"]] == [0, 1]
    git(proj, "add", "a.txt")  # staged changes are shown too
    assert len(ps.file_diff(proj, "a.txt")["hunks"]) == 2
    (Path(proj) / "n.txt").write_text("x\ny\n")
    u = ps.file_diff(proj, "n.txt")
    assert u["untracked"] and not u["revertable"] and u["hunks"][0]["lines"] == ["+x", "+y"]
    (Path(proj) / "b.bin").write_bytes(b"\x00\x01\x02" * 10)
    assert ps.file_diff(proj, "b.bin")["binary"]
    big = Path(proj) / "big.txt"
    big.write_text("z\n" * 200000)
    assert ps.file_diff(proj, "big.txt")["hunks"][0]["lines"][-1].startswith("... ")
    assert ps.file_diff(proj, "gone.txt")["hunks"] == []  # nothing changed: no hunks
    for bad in ("../x", "/etc/passwd", "", "a/../../x"):
        with pytest.raises(ServiceError):
            ps.file_diff(proj, bad)


def test_revert_needs_confirmation_and_works_per_hunk_and_per_file(proj):
    edit_two_places(proj)
    with pytest.raises(ServiceError, match="confirm"):
        ps.revert({"path": proj, "file": "a.txt", "hunk": 0})
    ps.revert({"path": proj, "file": "a.txt", "hunk": 0, "confirm": True})
    text = (Path(proj) / "a.txt").read_text()
    assert "one" in text and "EIGHT" in text  # only hunk 0 went back
    git(proj, "add", "a.txt")
    ps.revert({"path": proj, "file": "a.txt", "hunk": 0, "confirm": True})  # staged hunk
    assert (
        "eight" in (Path(proj) / "a.txt").read_text() and git(proj, "status", "--porcelain") == ""
    )
    edit_two_places(proj)
    ps.revert({"path": proj, "file": "a.txt", "confirm": True})
    assert git(proj, "status", "--porcelain") == ""
    with pytest.raises(ServiceError, match="no such hunk"):
        ps.revert({"path": proj, "file": "a.txt", "hunk": 3, "confirm": True})
    (Path(proj) / "n.txt").write_text("n")
    with pytest.raises(ServiceError, match="untracked"):
        ps.revert({"path": proj, "file": "n.txt", "confirm": True})
    assert (Path(proj) / "n.txt").exists()


# ------------------------------------------------------------------------- commit, push, pull


def test_commit_selected_files_only(proj):
    (Path(proj) / "x.txt").write_text("x")
    (Path(proj) / "y.txt").write_text("y")
    with pytest.raises(ServiceError, match="select"):
        ps.commit({"path": proj, "message": "m", "files": []})
    with pytest.raises(ServiceError, match="message"):
        ps.commit({"path": proj, "message": " ", "files": ["x.txt"]})
    res = ps.commit({"path": proj, "message": "only x", "files": ["x.txt"]})
    assert res["commit"]["files"] == ["x.txt"] and res["push"] is None and res["push_error"] is None
    assert git(proj, "status", "--porcelain").strip() == "?? y.txt"
    with pytest.raises(ServiceError):
        ps.commit({"path": proj, "message": "m", "files": ["../x"]})


def test_commit_and_push_then_a_push_that_is_behind_is_refused(tmp_path, proj):
    bare_remote(tmp_path, proj)
    (Path(proj) / "x.txt").write_text("x")
    res = ps.commit({"path": proj, "message": "x", "files": ["x.txt"], "push": True,
                     "override_reason": "first push in a test"})  # fmt: skip
    assert res["push"]["branch"] == "dev" and res["push_error"] is None
    assert ps.git_state(proj)["upstream"] is True
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", "-b", "dev", str(tmp_path / "remote.git"), str(clone)], check=True
    )
    git(clone, "config", "user.email", "x@y")
    git(clone, "config", "user.name", "x")
    (clone / "z.txt").write_text("z")
    git(clone, "add", "-A")
    git(clone, "commit", "-qm", "z")
    git(clone, "push", "-q")
    (Path(proj) / "w.txt").write_text("w")
    res = ps.commit({"path": proj, "message": "w", "files": ["w.txt"], "push": True})
    assert (
        res["commit"]["message"] == "w" and "behind" in res["push_error"]
    )  # committed, push refused
    with pytest.raises(ServiceError, match="behind"):
        ps.push({"path": proj, "force": True, "confirm_force": "force-push:dev"})  # never forced
    assert git(tmp_path / "remote.git", "log", "-1", "--format=%s", "dev").strip() == "z"
    out = ps.pull({"path": proj})
    assert out["ok"] and out["conflicts"] == []
    assert ps.push({"path": proj})["forced"] is False


def test_first_push_is_blocked_by_the_project_check_unless_a_reason_is_given(tmp_path, proj):
    bare_remote(tmp_path, proj)
    (Path(proj) / "key.txt").write_text("aws_secret_access_key = AKIAABCDEFGHIJKLMNOP\n")
    git(proj, "add", "-A")
    git(proj, "commit", "-qm", "oops")
    with pytest.raises(ServiceError, match="project check failed"):
        ps.push({"path": proj})
    assert ps.push({"path": proj, "override_reason": "test key"})["override_reason"] == "test key"


def test_pull_conflicts_are_resolved_per_hunk(tmp_path, proj):
    bare_remote(tmp_path, proj)
    ps.push({"path": proj, "override_reason": "test"})
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", "-b", "dev", str(tmp_path / "remote.git"), str(clone)], check=True
    )
    git(clone, "config", "user.email", "x@y")
    git(clone, "config", "user.name", "x")
    (clone / "a.txt").write_text(BODY.replace("one", "ONE-theirs").replace("eight", "EIGHT-theirs"))
    git(clone, "commit", "-qam", "theirs")
    git(clone, "push", "-q")
    (Path(proj) / "a.txt").write_text(
        BODY.replace("one", "ONE-mine").replace("eight", "EIGHT-mine")
    )
    ps.commit({"path": proj, "message": "mine", "files": ["a.txt"]})
    out = ps.pull({"path": proj})
    assert not out["ok"] and out["conflicts"] == ["a.txt"]
    c = ps.conflicts(proj)
    assert c["merging"] and c["files"][0]["path"] == "a.txt" and len(c["files"][0]["hunks"]) == 2
    assert ps.git_state(proj)["merging"] is True
    with pytest.raises(ServiceError, match="choice"):
        ps.resolve({"path": proj, "file": "a.txt", "hunk": 0, "choice": "zzz"})
    with pytest.raises(ServiceError, match="unresolved"):
        ps.resolve({"path": proj, "complete": True})
    r = ps.resolve({"path": proj, "file": "a.txt", "hunk": 0, "choice": "mine"})
    assert r["remaining_hunks"] == 1
    r = ps.resolve({"path": proj, "file": "a.txt", "hunk": 0, "choice": "theirs"})
    assert r["remaining_hunks"] == 0 and r["staged"]
    res = ps.resolve({"path": proj, "complete": True, "message": "merged"})
    assert res["committed"] and (Path(proj) / "a.txt").read_text().startswith("ONE-mine")
    assert "EIGHT-theirs" in (Path(proj) / "a.txt").read_text()
    assert ps.conflicts(proj) == {"merging": False, "files": []}


def test_resolve_a_whole_file(tmp_path, proj):
    git(proj, "checkout", "-q", "-b", "side")
    (Path(proj) / "a.txt").write_text("side\n")
    git(proj, "commit", "-qam", "side")
    git(proj, "checkout", "-q", "dev")
    (Path(proj) / "a.txt").write_text("dev\n")
    git(proj, "commit", "-qam", "dev")
    assert (
        subprocess.run(
            ["git", "merge", "side"], check=False, cwd=proj, capture_output=True
        ).returncode
        != 0
    )
    r = ps.resolve({"path": proj, "file": "a.txt", "choice": "both"})
    assert r["staged"] and (Path(proj) / "a.txt").read_text() == "dev\nside\n"
    assert ps.resolve({"path": proj, "complete": True})["committed"]


# ------------------------------------------------------------------ branches, stash, versions


def test_branches_create_switch_with_stash_and_delete(proj):
    assert ps.branch({"path": proj, "op": "create", "name": "exp"})["branch"] == "exp"
    (Path(proj) / "a.txt").write_text("dirty\n")
    with pytest.raises(ServiceError):
        ps.branch({"path": proj, "op": "switch", "name": "main"})  # git refuses: would lose changes
    res = ps.branch({"path": proj, "op": "switch", "name": "main", "stash": True})
    assert res["stashed"] and ps.git_state(proj)["branch"] == "main"
    assert len(ps.git_state(proj)["stashes"]) == 1
    ps.stash({"path": proj, "op": "drop", "ref": "stash@{0}", "confirm": True})
    ps.branch({"path": proj, "op": "switch", "name": "dev"})
    ps.branch({"path": proj, "op": "delete", "name": "exp", "confirm": True})
    assert "exp" not in {b["name"] for b in ps.git_state(proj)["branches"]}
    with pytest.raises(ServiceError, match="confirm"):
        ps.branch({"path": proj, "op": "delete", "name": "dev"})
    with pytest.raises(ServiceError):
        ps.branch({"path": proj, "op": "create", "name": ""})
    with pytest.raises(ServiceError, match="unknown"):
        ps.branch({"path": proj, "op": "rebase", "name": "x"})
    with pytest.raises(ServiceError):
        ps.branch({"path": proj, "op": "create", "name": "-x"})  # an option is not a branch


def test_stash_save_apply_and_drop_needs_confirmation(proj):
    (Path(proj) / "a.txt").write_text("wip\n")
    ps.stash({"path": proj, "op": "save", "message": "WIP viewer"})
    assert git(proj, "status", "--porcelain") == ""
    st = ps.git_state(proj)["stashes"]
    assert len(st) == 1 and "WIP viewer" in st[0]["message"]
    ps.stash({"path": proj, "op": "apply", "ref": "stash@{0}"})
    assert (Path(proj) / "a.txt").read_text() == "wip\n"
    with pytest.raises(ServiceError, match="confirm"):
        ps.stash({"path": proj, "op": "drop", "ref": "stash@{0}"})
    ps.stash({"path": proj, "op": "drop", "ref": "stash@{0}", "confirm": True})
    assert ps.git_state(proj)["stashes"] == []
    with pytest.raises(ServiceError, match="unknown"):
        ps.stash({"path": proj, "op": "zap"})
    with pytest.raises(ServiceError):
        ps.stash({"path": proj, "op": "apply", "ref": "bogus"})


def test_versions_create_and_go_back_as_a_new_commit(proj):
    ps.version({"path": proj, "op": "create", "tag": "v0.9", "message": "first"})
    (Path(proj) / "a.txt").write_text("later\n")
    git(proj, "commit", "-qam", "later")
    before = git(proj, "rev-list", "--count", "HEAD").strip()
    res = ps.version({"path": proj, "op": "restore", "tag": "v0.9"})
    assert int(git(proj, "rev-list", "--count", "HEAD")) > int(before) and res["short"]
    assert (Path(proj) / "a.txt").read_text().startswith("one")
    assert ps.git_state(proj)["versions"][0]["tag"] == "v0.9"
    with pytest.raises(ServiceError, match="unknown"):
        ps.version({"path": proj, "op": "delete", "tag": "v0.9"})
    with pytest.raises(ServiceError):
        ps.version({"path": proj, "op": "create", "tag": "bad name"})


# ---------------------------------------------------------------------------------- worktrees


def test_worktrees_add_list_and_remove_dirty_needs_a_typed_name(proj):
    res = ps.worktree({"path": proj, "op": "add", "name": "exp1"})
    assert res["branch"] == "exp1" and ".dlnet/worktree/exp1" in res["path"]
    rows = ps.worktrees(proj)["worktrees"]
    assert len(rows) == 2 and rows[0]["is_main"] and rows[1]["branch"] == "exp1"
    (Path(res["path"]) / "w.txt").write_text("w")
    with pytest.raises(ServiceError):
        ps.worktree({"path": proj, "op": "remove", "name": "exp1"})  # dirty: refused
    with pytest.raises(ServiceError, match="type"):
        ps.worktree({"path": proj, "op": "remove", "name": "exp1", "force": True,
                     "confirm_name": "nope"})  # fmt: skip
    ps.worktree(
        {"path": proj, "op": "remove", "name": "exp1", "force": True, "confirm_name": "exp1"}
    )
    assert len(ps.worktrees(proj)["worktrees"]) == 1
    ps.worktree({"path": proj, "op": "add", "name": "w2", "branch": "feature", "base": "main"})
    ps.worktree({"path": proj, "op": "remove", "name": "w2"})
    with pytest.raises(ServiceError, match="unknown"):
        ps.worktree({"path": proj, "op": "move", "name": "x"})
    with pytest.raises(ServiceError):
        ps.worktree({"path": proj, "op": "add", "name": "bad/name"})


# ----------------------------------------------------------------------------------- GitHub


def test_github_without_gh_or_remote(proj):
    res = ps.github(proj)  # no gh on PATH (guard in conftest) and no remote
    assert res["auth"]["authenticated"] is False and res["auth"]["missing"] is True
    assert res["linked"] is False and res["issues"] == [] and res["prs"] == []


def test_github_card_reads_state_and_visibility_needs_a_typed_name(proj, fake_bins):
    git(proj, "remote", "add", "origin", "https://github.com/me/demo.git")
    fake_bins.script(
        "gh", stdout="Logged in to github.com account me (keyring)\n", args=["auth", "status"]
    )
    view = {"nameWithOwner": "me/demo", "visibility": "PUBLIC", "isPrivate": False,
            "url": "https://github.com/me/demo", "forkCount": 2}  # fmt: skip
    fake_bins.script("gh", stdout=json.dumps(view), args=["repo", "view"])
    fake_bins.script(
        "gh",
        stdout=json.dumps([{"number": 12, "title": "bug", "state": "OPEN"}]),
        args=["issue", "list"],
    )
    fake_bins.script(
        "gh",
        stdout=json.dumps([{"number": 7, "title": "pr", "state": "OPEN"}]),
        args=["pr", "list"],
    )
    fake_bins.script(
        "gh", stdout=json.dumps([{"tagName": "v1.0", "name": "v1.0"}]), args=["release", "list"]
    )
    res = ps.github(proj)
    assert (
        res["auth"]["account"] == "me" and res["linked"] and res["repo"]["visibility"] == "public"
    )
    assert res["repo"]["fork_count"] == 2 and res["issues"][0]["number"] == 12
    assert res["prs"][0]["number"] == 7 and res["releases"][0]["tagName"] == "v1.0"
    fake_bins.script("gh", stdout="", args=["repo", "edit"])
    with pytest.raises(ServiceError, match="private"):
        ps.visibility({"path": proj, "visibility": "private"})
    with pytest.raises(ServiceError, match="private"):
        ps.visibility({"path": proj, "visibility": "private", "confirm_visibility": "public"})
    with pytest.raises(ServiceError):
        ps.visibility({"path": proj, "visibility": "internal", "confirm_visibility": "internal"})
    assert not any("edit" in c for c in fake_bins.calls("gh"))
    assert (
        ps.visibility({"path": proj, "visibility": "private", "confirm_visibility": "private"})[
            "visibility"
        ]
        == "private"
    )
    assert "edit" in fake_bins.calls("gh")[-1]


def test_github_lists_degrade_to_an_error_note(proj, fake_bins):
    git(proj, "remote", "add", "origin", "https://github.com/me/demo.git")
    fake_bins.script("gh", stdout="Logged in to github.com account me\n", args=["auth", "status"])
    fake_bins.script("gh", stderr="Could not resolve", code=1, args=["repo", "view"])
    fake_bins.script("gh", stderr="boom", code=1, args=["issue", "list"])
    res = ps.github(proj)
    assert res["linked"] is False and "Could not resolve" in res["repo_error"]
    assert (
        res["issues"] == [] and res["errors"] == []
    )  # nothing is asked of an unreachable repository
    fake_bins.script(
        "gh",
        stdout=json.dumps({"nameWithOwner": "me/demo", "isPrivate": True}),
        args=["repo", "view"],
    )
    fake_bins.script("gh", stderr="no pr", code=1, args=["pr", "list"])
    fake_bins.script("gh", stderr="no rel", code=1, args=["release", "list"])
    res = ps.github(proj)
    assert res["linked"] and res["repo"]["visibility"] == "private"
    assert res["issues"] == [] and len(res["errors"]) == 3


# ------------------------------------------------------------------------------------ health


def test_health_runs_the_project_check(proj):
    res = ps.health(proj)
    assert (
        res["check"]["ok"]
        and res["config"]["name"] == "demo"
        and res["config"]["work_branch"] == "dev"
    )
    (Path(proj) / "key.txt").write_text("aws_secret_access_key = AKIAABCDEFGHIJKLMNOP\n")
    res = ps.health(proj)
    assert not res["check"]["ok"] and res["check"]["errors"][0]["kind"]
    bad = Path(proj) / ".gitignore"
    bad.write_text("")
    kinds = {w["kind"] for w in ps.health(proj)["check"]["warnings"]}
    assert "missing_gitignore" in kinds


def test_gitops_errors_become_service_errors(proj):
    with pytest.raises(ServiceError) as ei:
        ps.push({"path": proj})  # no remote
    assert ei.value.error_id == "E-GITOPS" and "origin" in str(ei.value)
    assert ps.guard(lambda: 7)() == 7


def test_invalid_branch_name_and_huge_tracked_hunk(proj):
    with pytest.raises(ServiceError, match="not a valid branch"):
        ps.branch({"path": proj, "op": "create", "name": "bad name"})
    big = Path(proj) / "big.txt"
    big.write_text("a\n" * 3000)
    git(proj, "add", "-A")
    git(proj, "commit", "-qm", "big")
    big.write_text("b\n" * 3000)
    lines = ps.file_diff(proj, "big.txt")["hunks"][0]["lines"]
    assert lines[-1] == "... truncated" and len(lines) == ps.MAX_DIFF_LINES + 1


def test_log_is_topological_even_with_equal_timestamps(proj):
    """Children always come before parents (the lane layout needs it), also when every commit has the
    same time, as in fast scripts."""
    env = {"GIT_COMMITTER_DATE": "2020-01-01T00:00:00", "GIT_AUTHOR_DATE": "2020-01-01T00:00:00"}
    import os

    def gt(*a):
        subprocess.run(
            ["git", *a], cwd=proj, check=True, capture_output=True, env={**os.environ, **env}
        )

    gt("checkout", "-qb", "side")
    (Path(proj) / "s.txt").write_text("s")
    gt("add", "-A")
    gt("commit", "-qm", "side")
    gt("checkout", "-q", "dev")
    (Path(proj) / "d.txt").write_text("d")
    gt("add", "-A")
    gt("commit", "-qm", "dev2")
    gt("merge", "-q", "--no-ff", "side", "-m", "merge side")
    seen = set()
    for c in ps.git_state(proj)["log"]:
        assert not [p for p in c["parents"] if p in seen]  # a parent never precedes its child
        seen.add(c["hash"])
