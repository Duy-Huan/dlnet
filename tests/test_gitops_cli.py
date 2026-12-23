"""CLI tests for `dlnet project|git|worktree|github|version` (registered in cli.build_parser)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from dlnet import cli, cli_schema
from dlnet.cli_util import CliError


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    r = subprocess.run(
        ["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=True
    )
    return r.stdout


def test_gitops_commands_registered_in_parser_and_cli_schema() -> None:
    cmds = {c["name"]: c for c in cli_schema.commands()}
    for name in ("project", "git", "worktree", "github", "version"):
        assert name in cmds, f"missing command {name}"
        assert "options" in cmds[name]


def test_cli_project_and_git_and_worktree_flow(tmp_path: Path, monkeypatch, capsys) -> None:
    reg = tmp_path / "projects.json"
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(reg))
    proj = tmp_path / "demo"

    # project new / open / list / config / check
    assert (
        cli.main(["project", "new", str(proj), "--template", "bare", "--name", "demo", "--json"])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["name"] == "demo" and out["branch"] == "dev"

    assert cli.main(["project", "open", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "demo"

    assert cli.main(["project", "list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1

    assert (
        cli.main(
            ["project", "config", "--repo", str(proj), "--set", "main_example=hsi/ip", "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["main_example"] == "hsi/ip"

    assert cli.main(["project", "check", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Plant secret -> project check exits 1
    (proj / "leak.txt").write_text("AKIAIOSFODNN7EXAMPLE\n", encoding="utf-8")
    assert cli.main(["project", "check", "--repo", str(proj)]) == 1
    capsys.readouterr()
    (proj / "leak.txt").unlink()

    # git status, diff, commit, log, branch, stash
    (proj / "note.txt").write_text("hello\n", encoding="utf-8")
    assert cli.main(["git", "status", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["clean"] is False

    assert (
        cli.main(["git", "commit", "note.txt", "--repo", str(proj), "-m", "add note", "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["message"] == "add note"

    (proj / "note.txt").write_text("hello\nworld\n", encoding="utf-8")
    assert cli.main(["git", "diff", "--repo", str(proj), "--path", "note.txt"]) == 0
    assert "+world" in capsys.readouterr().out

    assert (
        cli.main(["git", "stash", "--repo", str(proj), "--op", "save", "-m", "wip", "--json"]) == 0
    )
    capsys.readouterr()
    assert cli.main(["git", "stash", "--repo", str(proj), "--op", "list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert cli.main(["git", "stash", "--repo", str(proj), "--op", "pop", "--json"]) == 0
    capsys.readouterr()
    assert cli.main(["git", "commit", "--repo", str(proj), "--all", "-m", "update note"]) == 0
    capsys.readouterr()

    assert cli.main(["git", "log", "--repo", str(proj), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 2

    assert (
        cli.main(
            ["git", "branch", "--repo", str(proj), "--op", "create", "--name", "exp", "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["branch"] == "exp"
    assert (
        cli.main(
            ["git", "branch", "--repo", str(proj), "--op", "switch", "--name", "dev", "--json"]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli.main(
            ["git", "branch", "--repo", str(proj), "--op", "delete", "--name", "exp", "--json"]
        )
        == 0
    )
    capsys.readouterr()

    # worktree add / list / remove
    assert (
        cli.main(["worktree", "add", "wt1", "--repo", str(proj), "--branch", "wt-br", "--json"])
        == 0
    )
    wt_out = json.loads(capsys.readouterr().out)
    assert wt_out["branch"] == "wt-br"

    assert cli.main(["worktree", "list", "--repo", str(proj), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2

    assert cli.main(["worktree", "remove", "wt1", "--repo", str(proj), "--json"]) == 0
    capsys.readouterr()


def test_cli_push_pull_resolve_version_and_github(tmp_path: Path, fake_bins, capsys) -> None:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    proj = tmp_path / "proj"
    assert (
        cli.main(["project", "new", str(proj), "--template", "bare", "--work-branch", "main"]) == 0
    )
    capsys.readouterr()
    _git(proj, "remote", "add", "origin", str(bare))

    # push and pull
    assert cli.main(["git", "push", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["branch"] == "main"
    assert cli.main(["git", "pull", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # resolve conflict via CLI
    _git(proj, "checkout", "-b", "other")
    (proj / "AGENTS.md").write_text("theirs\n", encoding="utf-8")
    _git(proj, "add", "AGENTS.md")
    _git(proj, "commit", "-m", "other")
    _git(proj, "checkout", "main")
    (proj / "AGENTS.md").write_text("mine\n", encoding="utf-8")
    _git(proj, "add", "AGENTS.md")
    _git(proj, "commit", "-m", "mine")
    subprocess.run(
        ["git", "merge", "--no-edit", "other"], cwd=str(proj), capture_output=True, check=False
    )

    assert cli.main(["git", "resolve", "--repo", str(proj), "--json"]) == 0
    assert "AGENTS.md" in json.loads(capsys.readouterr().out)["conflicts"]

    assert (
        cli.main(["git", "resolve", "AGENTS.md", "--repo", str(proj), "--choice", "mine", "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["staged"] is True

    assert cli.main(["git", "resolve", "--repo", str(proj), "--complete", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["committed"] is True

    # version create / restore / release
    assert (
        cli.main(["version", "create", "v1.0", "--repo", str(proj), "-m", "first", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["tag"] == "v1.0"

    assert cli.main(["version", "restore", "v1.0", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tag"] == "v1.0"

    fake_bins.script(
        "gh", stdout="https://github.com/u/p/releases/tag/v1.0\n", args=["release", "create"]
    )
    assert cli.main(["version", "release", "v1.0", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tag"] == "v1.0"

    # github auth / repo / visibility / issue / pr / release
    fake_bins.script(
        "gh", stdout="Logged in to github.com account alice\n", args=["auth", "status"]
    )
    assert cli.main(["github", "auth", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["account"] == "alice"

    fake_bins.script("gh", stdout="https://github.com/alice/demo\n", args=["repo", "create"])
    assert (
        cli.main(["github", "repo", "demo", "--repo", str(proj), "--op", "create", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["visibility"] == "public"

    fake_bins.script(
        "gh",
        stdout=json.dumps(
            {
                "nameWithOwner": "alice/demo",
                "visibility": "PUBLIC",
                "isPrivate": False,
                "forkCount": 0,
                "url": "https://github.com/alice/demo",
            }
        ),
        args=["repo", "view"],
    )
    assert cli.main(["github", "visibility", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["visibility"] == "public"

    # Visibility change without --confirm fails cleanly with CliError
    with pytest.raises(CliError):
        cli.main(["github", "visibility", "--repo", str(proj), "--set", "private"])

    fake_bins.script("gh", stdout=json.dumps([]), args=["issue", "list"])
    assert cli.main(["github", "issue", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    fake_bins.script("gh", stdout=json.dumps([]), args=["pr", "list"])
    assert cli.main(["github", "pr", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    fake_bins.script("gh", stdout=json.dumps([]), args=["release", "list"])
    assert cli.main(["github", "release", "--repo", str(proj), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    # Cover remaining CLI branches: config read, invalid --set, missing args, branch list/compare/bad-op,
    # stash drop/bad-op, resolve inspect + per-hunk, github repo view/delete/bad-op, visibility --set --confirm, release create
    assert cli.main(["project", "config", "--repo", str(proj)]) == 0
    capsys.readouterr()
    with pytest.raises(CliError):
        cli.main(["project", "config", "--repo", str(proj), "--set", "badpair"])
    with pytest.raises(CliError):
        cli.main(["project", "new"])

    assert cli.main(["git", "branch", "--repo", str(proj), "--op", "list"]) == 0
    assert (
        cli.main(["git", "branch", "--repo", str(proj), "--op", "compare", "--base", "main"]) == 0
    )
    capsys.readouterr()
    with pytest.raises(CliError):
        cli.main(["git", "branch", "--repo", str(proj), "--op", "bogus"])

    (proj / "AGENTS.md").write_text("stash me\n", encoding="utf-8")
    assert cli.main(["git", "stash", "--repo", str(proj), "--op", "save"]) == 0
    assert cli.main(["git", "stash", "--repo", str(proj), "--op", "drop"]) == 0
    capsys.readouterr()
    with pytest.raises(CliError):
        cli.main(["git", "stash", "--repo", str(proj), "--op", "bogus"])

    # Per-hunk resolve inspect + --hunk 0 via CLI
    (proj / "AGENTS.md").write_text(
        "<<<<<<< HEAD\nmine\n=======\ntheirs\n>>>>>>> other\n", encoding="utf-8"
    )
    assert cli.main(["git", "resolve", "AGENTS.md", "--repo", str(proj), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["hunks"]) == 1
    assert (
        cli.main(
            [
                "git",
                "resolve",
                "AGENTS.md",
                "--repo",
                str(proj),
                "--choice",
                "theirs",
                "--hunk",
                "0",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["remaining_hunks"] == 0

    # GitHub repo view / delete / bad-op, visibility --set --confirm, release create
    assert cli.main(["github", "repo", "--repo", str(proj), "--op", "view"]) == 0
    capsys.readouterr()
    fake_bins.script("gh", stdout="deleted\n", args=["repo", "delete"])
    assert (
        cli.main(
            [
                "github",
                "repo",
                "alice/demo",
                "--repo",
                str(proj),
                "--op",
                "delete",
                "--confirm-delete",
                "alice/demo",
            ]
        )
        == 0
    )
    capsys.readouterr()
    with pytest.raises(CliError):
        cli.main(["github", "repo", "--repo", str(proj), "--op", "bogus"])

    fake_bins.script("gh", stdout="", args=["repo", "edit"])
    assert (
        cli.main(["github", "visibility", "--repo", str(proj), "--set", "private", "--confirm"])
        == 0
    )
    capsys.readouterr()

    fake_bins.script(
        "gh", stdout="https://github.com/alice/demo/releases/tag/v2.0\n", args=["release", "create"]
    )
    assert (
        cli.main(
            ["github", "release", "v2.0", "--repo", str(proj), "--op", "create", "--title", "V2"]
        )
        == 0
    )
    capsys.readouterr()
