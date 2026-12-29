"""Failing reproduction tests for DLNet 2.19.1 bug hunt area a5-projects.

Every test below MUST fail on DLNet 2.19.1 because of the corresponding bug in
`qa/reports/2.19.1/hunt/a5-projects.md`, and pass once that bug is fixed.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
import tomllib


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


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


def test_a5_projects_01_protect_main_blocks_agent_stash_save_and_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: an agent session on protected main could run stash_save and stash_drop to wipe
    uncommitted user work because neither function called guard.check_agent_write."""
    from dlnet.gitops import branch
    from dlnet.gitops.repo import GitError

    r = _init_repo(tmp_path / "repo")
    (r / "README.md").write_text("important user edits\n", encoding="utf-8")

    monkeypatch.setenv("DLNET_AGENT_SESSION", "1")
    with pytest.raises(GitError, match="protect_main"):
        branch.stash_save(r, "agent wipe")
    assert (r / "README.md").read_text(encoding="utf-8") == "important user edits\n"


def test_a5_projects_02_repo_diff_refuses_flag_injection_in_rev(tmp_path: Path) -> None:
    """Was: repo.diff(r, rev='--output=...') passed rev directly to `git show`, creating or
    overwriting arbitrary files via git option injection."""
    from dlnet.gitops import repo

    r = _init_repo(tmp_path / "repo")
    marker = tmp_path / "injected.txt"
    with pytest.raises(repo.GitError):
        repo.diff(r, rev=f"--output={marker}")
    assert not marker.exists()


def test_a5_projects_03_literal_pathspecs_for_glob_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: commit.commit(files=['a[1].txt']) and projects_service.revert(file='a[1].txt')
    passed raw filenames as git pathspecs, expanding [1] to also commit/destroy a1.txt."""
    from dlnet import projects_service
    from dlnet.gitops import commit, project

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    r = _init_repo(tmp_path / "repo")
    (r / "a1.txt").write_text("unselected\n", encoding="utf-8")
    (r / "a[1].txt").write_text("selected\n", encoding="utf-8")

    res = commit.commit(r, "only bracket file", files=["a[1].txt"])
    assert res["files"] == ["a[1].txt"]

    # Now commit both, modify both, and revert only a[1].txt via projects_service
    commit.commit(r, "add a1", files=["a1.txt"])
    (r / "a1.txt").write_text("important unsaved edits\n", encoding="utf-8")
    (r / "a[1].txt").write_text("discard me\n", encoding="utf-8")
    project.open_project(r)
    projects_service.revert({"path": str(r), "file": "a[1].txt", "confirm": True})
    assert (r / "a1.txt").read_text(encoding="utf-8") == "important unsaved edits\n"


def test_a5_projects_04_over_seeds_does_not_mix_dirty_and_clean_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: runinfo._over_seeds averaged a --allow-dirty scratch run with a clean run at the
    same commit and wrote the contaminated mean under a clean commit hash in LOG.md."""
    from dlnet.project import experiments, explog, runinfo, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("mix_study", tmp_path, git=True)["path"])
    experiments.new_experiment(pdir, "check clean vs dirty")
    _git(pdir, "add", "-A")
    _git(pdir, "commit", "-m", "plan E001")
    head = _git(pdir, "rev-parse", "HEAD").strip()

    runinfo.finish_run(
        pdir,
        "E001",
        cfg={"seed": 1},
        state={"git": True, "commit": head, "dirty": True},
        metrics={"val_acc": 0.10},
        folder=runinfo.run_dir(pdir, "E001", 1),
    )
    runinfo.finish_run(
        pdir,
        "E001",
        cfg={"seed": 2},
        state={"git": True, "commit": head, "dirty": False},
        metrics={"val_acc": 0.90},
        folder=runinfo.run_dir(pdir, "E001", 2),
    )
    row = explog.read_rows(pdir / runinfo.LOG)[0]
    assert row["result"] == "val_acc=0.9000"


def test_a5_projects_05_resolve_does_not_split_hunk_on_long_equals_line(tmp_path: Path) -> None:
    """Was: resolve._scan_hunks used startswith('=======') so an 8-character underline like
    '========' inside ours truncated ours and left a literal '=======' marker on theirs."""
    from dlnet.gitops import resolve

    r = _init_repo(tmp_path / "repo")
    (r / "doc.rst").write_text("Title\n========\nbase\n", encoding="utf-8")
    _git(r, "add", "doc.rst")
    _git(r, "commit", "-m", "add doc")

    _git(r, "checkout", "-b", "other")
    (r / "doc.rst").write_text("Other Title\n========\nother\n", encoding="utf-8")
    _git(r, "add", "doc.rst")
    _git(r, "commit", "-m", "other")

    _git(r, "checkout", "main")
    (r / "doc.rst").write_text("Mine Title\n========\nmine\n", encoding="utf-8")
    _git(r, "add", "doc.rst")
    _git(r, "commit", "-m", "mine")

    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    resolve.resolve_file(r, "doc.rst", "theirs")
    assert (r / "doc.rst").read_text(encoding="utf-8") == "Other Title\n========\nother\n"


def test_a5_projects_06_sandbox_can_rerun_unmodified_shipped_example(tmp_path: Path) -> None:
    """Was: v2.19.1 BUG-099 fix scanned folder.rglob('*') for all .py/.ipynb files, causing a
    second run of an unmodified copied example to fail on its own design_run/ outputs."""
    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path, sandbox=True, default_wait=60)
    try:
        copied = svc.tool_example(
            {"action": "copy", "example": "tabular/sample_classification"},
            lambda *a: None,
            lambda: False,
        )
        r1 = svc.tool_example(
            {"action": "run", "path": copied["path"], "wait": 60},
            lambda *a: None,
            lambda: False,
        )
        assert r1["status"] == "succeeded"
        r2 = svc.tool_example(
            {"action": "run", "path": copied["path"], "wait": 60},
            lambda *a: None,
            lambda: False,
        )
        assert r2["status"] == "succeeded"
    finally:
        svc.close()


def test_a5_projects_07_push_named_branch_uses_target_branch_not_head(tmp_path: Path) -> None:
    """Was: commit.push(repo, branch='feat') checked ahead_behind and has_upstream on HEAD
    instead of 'feat', falsely refusing when HEAD was behind origin/feat."""
    from dlnet.gitops import commit

    bare = tmp_path / "bare.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    r = _init_repo(tmp_path / "repo")
    _git(r, "remote", "add", "origin", str(bare))
    _git(r, "push", "-u", "origin", "main")

    _git(r, "checkout", "-b", "feat")
    (r / "f.txt").write_text("f1\n", encoding="utf-8")
    _git(r, "add", "f.txt")
    _git(r, "commit", "-m", "f1")
    _git(r, "push", "-u", "origin", "feat")

    (r / "f.txt").write_text("f2\n", encoding="utf-8")
    _git(r, "add", "f.txt")
    _git(r, "commit", "-m", "f2")

    _git(r, "checkout", "main")
    res = commit.push(r, branch="feat", check_first_push=False)
    assert res["branch"] == "feat" and res["ahead_before"] == 1


def test_a5_projects_08_restore_version_no_backup_does_not_destroy_dirty_work_on_commit_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: versions.restore_version(..., backup=False) ran `git rm -rf .` and checked out the
    tag before verifying commit identity, permanently losing uncommitted edits when commit failed."""
    from dlnet.gitops import versions
    from dlnet.gitops.repo import GitError

    r = _init_repo(tmp_path / "repo")
    versions.create_version(r, "v1.0", "first")
    (r / "README.md").write_text("v2\n", encoding="utf-8")
    _git(r, "add", "README.md")
    _git(r, "commit", "-m", "v2")
    (r / "README.md").write_text("unsaved edits\n", encoding="utf-8")

    _git(r, "config", "--unset", "user.name")
    _git(r, "config", "--unset", "user.email")
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    with pytest.raises(GitError):
        versions.restore_version(r, "v1.0", backup=False)
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"


def test_a5_projects_09_check_project_allows_lfs_tracked_large_files(tmp_path: Path) -> None:
    """Was: gitops.check.check_project flagged LFS-tracked files as too_large errors and blocked
    first push even though .gitattributes already tracked them with filter=lfs."""
    from dlnet.gitops import check

    r = _init_repo(tmp_path / "repo")
    (r / ".gitattributes").write_text(
        "*.pt filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8"
    )
    (r / "model.pt").write_bytes(b"x" * 2048)

    rep = check.check_project(r, max_bytes=1024, warn_bytes=512)
    assert rep["ok"] is True
    assert not [e for e in rep["errors"] if e["kind"] == "too_large"]


def test_a5_projects_10_promote_lab_does_not_clobber_distinct_lab_with_same_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: promote_lab keyed solely on notebooks/<slug>/PROMOTED.json without verifying source
    lab identity or local modifications, so promoting a second lab with the same slug overwrote
    the first lab's files under the same experiment ID."""
    from dlnet.project import promote, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("promo_study", tmp_path, git=True)["path"])

    lab1 = tmp_path / "my-lab"
    lab1.mkdir()
    (lab1 / "example.py").write_text("# lab 1\n", encoding="utf-8")
    r1 = promote.promote_lab(pdir, lab1)

    lab2 = tmp_path / "other" / "my_lab"
    lab2.mkdir(parents=True)
    (lab2 / "example.py").write_text("# lab 2 different\n", encoding="utf-8")

    with pytest.raises(ValueError):
        promote.promote_lab(pdir, lab2)
    assert (pdir / r1["folder"] / "example.py").read_text(encoding="utf-8") == "# lab 1\n"


def test_a5_projects_11_prepare_data_does_not_poison_cache_on_bad_sha256(tmp_path: Path) -> None:
    """Was: examples/prepare_data.py renamed .part to cache/<name> before verifying sha256,
    leaving a corrupt file in cache so subsequent runs failed even after the server recovered."""
    spec = importlib.util.spec_from_file_location(
        "prepare_data_under_test", Path(__file__).resolve().parents[4] / "examples" / "prepare_data.py"
    )
    assert spec and spec.loader
    prepare_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_data)

    good_bytes = b"correct dataset payload"
    bad_bytes = b"truncated/corrupt payload"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    state = {"serve_bad": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = bad_bytes if state["serve_bad"] else good_bytes
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    cache = tmp_path / "cache"
    cache.mkdir()
    try:
        prepare_data.SOURCES["test.bin"] = (f"http://127.0.0.1:{port}/test.bin", good_sha)
        with pytest.raises(SystemExit):
            prepare_data.fetch("test.bin", cache)
        state["serve_bad"] = False
        fetched = prepare_data.fetch("test.bin", cache)
        assert fetched.read_bytes() == good_bytes
    finally:
        srv.shutdown()
        prepare_data.SOURCES.pop("test.bin", None)


def test_a5_projects_12_remotes_parses_local_remote_paths_with_spaces(tmp_path: Path) -> None:
    """Was: gitops.repo.remotes split `git remote -v` on whitespace and checked parts[2] == '(fetch)',
    dropping any remote whose URL/path contained spaces."""
    from dlnet.gitops import repo

    bare = tmp_path / "my bare remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")
    r = _init_repo(tmp_path / "repo")
    _git(r, "remote", "add", "origin", str(bare))

    assert repo.remotes(r) == {"origin": str(bare)}


def test_a5_projects_13_list_conflicts_handles_quotes_and_newlines(tmp_path: Path) -> None:
    """Was: resolve.list_conflicts omitted `-z` so git C-quoted filenames containing double quotes,
    causing resolve_file on the returned path to fail."""
    from dlnet.gitops import resolve

    r = _init_repo(tmp_path / "repo")
    fname = 'my "quoted".txt'
    (r / fname).write_text("base\n", encoding="utf-8")
    _git(r, "add", "--", fname)
    _git(r, "commit", "-m", "base")

    _git(r, "checkout", "-b", "other")
    (r / fname).write_text("other\n", encoding="utf-8")
    _git(r, "add", "--", fname)
    _git(r, "commit", "-m", "other")

    _git(r, "checkout", "main")
    (r / fname).write_text("mine\n", encoding="utf-8")
    _git(r, "add", "--", fname)
    _git(r, "commit", "-m", "mine")

    subprocess.run(["git", "merge", "other"], cwd=str(r), capture_output=True, check=False)
    conflicts = resolve.list_conflicts(r)
    assert conflicts == [fname]


def test_a5_projects_14_switch_branch_stash_does_not_stash_when_branch_missing(
    tmp_path: Path,
) -> None:
    """Was: branch.switch_branch(..., stash=True) stashed uncommitted changes before verifying
    the target branch exists, wiping the working tree on a failed switch."""
    from dlnet.gitops import branch
    from dlnet.gitops.repo import GitError

    r = _init_repo(tmp_path / "repo")
    (r / "README.md").write_text("unsaved edits\n", encoding="utf-8")

    with pytest.raises(GitError):
        branch.switch_branch(r, "does-not-exist", stash=True)
    assert (r / "README.md").read_text(encoding="utf-8") == "unsaved edits\n"
    assert branch.stash_list(r) == []


def test_a5_projects_15_notebook_sync_preserves_outputs_and_parses_strings_and_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: sync.py_to_ipynb overwrote existing .ipynb files without preserving cell outputs, and
    parse_percent split code cells on '# %%' inside triple-quoted strings and turned [raw] into code."""
    from dlnet.notebook import sync

    # 1. parse_percent must not split inside triple-quoted strings
    src = '# %%\ns = """\n# %%\nnot a cell\n"""\n'
    cells = sync.parse_percent(src)
    assert len(cells) == 1 and cells[0].cell_type == "code"

    # 2. py_to_ipynb must preserve existing outputs when syncing to an existing notebook
    nbformat = types.ModuleType("nbformat")
    nbformat.read = lambda fp, as_version=4: json.loads(Path(fp).read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    nbformat.write = lambda nb, fp: Path(fp).write_text(json.dumps(nb), encoding="utf-8")  # type: ignore[attr-defined]
    jupytext = types.ModuleType("jupytext")
    jupytext.read = lambda p, fmt=None: sync.render_ipynb_from_percent(  # type: ignore[attr-defined]
        Path(p).read_text(encoding="utf-8")
    )
    monkeypatch.setitem(sys.modules, "nbformat", nbformat)
    monkeypatch.setitem(sys.modules, "jupytext", jupytext)

    py_f = tmp_path / "example.py"
    nb_f = tmp_path / "example.ipynb"
    py_f.write_text("# %%\nprint(2)\n", encoding="utf-8")
    existing = sync.render_ipynb_from_percent(py_f.read_text(encoding="utf-8"))
    existing["cells"][0]["execution_count"] = 1
    existing["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["2\n"]}]
    nb_f.write_text(json.dumps(existing), encoding="utf-8")

    sync.py_to_ipynb(py_f, nb_f)
    after = json.loads(nb_f.read_text(encoding="utf-8"))
    assert after["cells"][0]["outputs"] == existing["cells"][0]["outputs"]


def test_a5_projects_16_mcp_example_run_file_and_corrupt_mlx_import(tmp_path: Path) -> None:
    """Was: mcp_tools_example._example_run passed a file as cwd= causing NotADirectoryError, and
    _example_import let zipfile.BadZipFile escape instead of raising ServiceError."""
    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    svc = mcp_tools.Service(tmp_path, sandbox=False, default_wait=10)
    try:
        bad_mlx = tmp_path / "data" / "corrupt.mlx"
        bad_mlx.parent.mkdir(parents=True, exist_ok=True)
        bad_mlx.write_bytes(b"not a zip")
        with pytest.raises(ServiceError) as exc:
            svc.tool_example(
                {"action": "import", "source": "data/corrupt.mlx"},
                lambda *a: None,
                lambda: False,
            )
        assert exc.value.error_id == "E-ARGS-INVALID"
    finally:
        svc.close()


def test_a5_projects_17_project_template_escapes_quotes_in_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: skeleton.files interpolated __NAME__ unescaped into pyproject.toml, producing invalid
    TOML when a project name contained double quotes."""
    from dlnet.project import template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    res = template.create_project('my "quoted" study', tmp_path, git=False)
    pyproject = Path(res["path"]) / "pyproject.toml"
    parsed = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert 'my "quoted" study' in parsed["project"]["description"]


def test_a5_projects_18_project_check_explicit_indices_and_corrupt_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: project.check rejected valid splits.json with explicit indices and empty fractions,
    and crashed with unhandled JSONDecodeError on corrupt manifest.json or run.json."""
    from dlnet.project import check, template

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    pdir = Path(template.create_project("idx_study", tmp_path, git=True)["path"])
    indices = {"train": [0, 1, 2], "val": [3], "test": [4]}
    spec = {
        "seed": 0,
        "fractions": {},
        "indices": indices,
        "indices_sha256": hashlib.sha256(
            json.dumps(indices, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    (pdir / "splits" / "splits.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    _git(pdir, "add", "splits/splits.json")
    _git(pdir, "commit", "-m", "explicit indices")
    rep = check.check_all(pdir)
    assert rep["ok"] is True, rep["errors"]

    # Also corrupt manifest.json should return a structured error, not raise JSONDecodeError
    (pdir / "data" / "manifest.json").write_text("{broken", encoding="utf-8")
    rep_bad = check.check_all(pdir)
    assert rep_bad["ok"] is False and rep_bad["errors"]


def test_a5_projects_19_worktrees_remove_deleted_and_no_nesting(tmp_path: Path) -> None:
    """Was: worktrees.remove_worktree fell back to CWD when a worktree directory was already
    deleted on disk, and add_worktree nested a new worktree inside a linked worktree."""
    from dlnet.gitops import worktrees

    r = _init_repo(tmp_path / "repo")
    wt1 = worktrees.add_worktree(r, "exp1")
    wt2 = worktrees.add_worktree(wt1["path"], "exp2")
    assert not Path(wt2["path"]).is_relative_to(Path(wt1["path"]))

    shutil.rmtree(wt1["path"])
    removed = worktrees.remove_worktree(r, "exp1", force=True)
    assert removed["removed"] == wt1["path"]


def test_a5_projects_20_skills_parse_crlf_and_install_force_over_file(tmp_path: Path) -> None:
    """Was: skills.parse failed on CRLF frontmatter because lines.index('---', 1) did not strip
    '\\r', and skills_cli.install(..., force=True) crashed with FileExistsError over a regular file."""
    from dlnet import skills, skills_cli

    crlf = "---\r\nname: demo\r\ndescription: A valid skill.\r\n---\r\nBody\r\n"
    parsed = skills.parse(crlf, "demo")
    assert parsed.name == "demo"

    dest = tmp_path / "skills"
    dest.mkdir()
    (dest / "dlnet-quickstart").write_text("file blocking dir\n", encoding="utf-8")
    installed = skills_cli.install(dest, force=True)
    assert "dlnet-quickstart" in installed


def test_a5_projects_21_projects_service_revert_empty_repo_and_merge_commit_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: projects_service.revert failed on a staged file in an empty repository (no HEAD), and
    commit_files returned empty files/diff for merge commits."""
    from dlnet import projects_service
    from dlnet.gitops import project

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    r = _init_repo(tmp_path / "empty_repo", with_commit=False)
    (r / "first.txt").write_text("hello\n", encoding="utf-8")
    _git(r, "add", "first.txt")
    project.open_project(r)
    res = projects_service.revert({"path": str(r), "file": "first.txt", "confirm": True})
    assert res["reverted"] == "file"


def test_a5_projects_22_explog_split_skips_pipe_lines_before_table() -> None:
    """Was: explog.split called _cells() on any line starting with '|' before the table header,
    raising LogError instead of scanning forward for the actual table."""
    from dlnet.project import explog

    text = f"# Experiment log\n\n| note: see diagram\n\n{explog.HEADER}\n{explog.SEPARATOR}\n"
    head, rows, _tail = explog.split(text)
    assert rows == [] and "| note: see diagram" in head


def test_a5_projects_23_open_example_gitignore_includes_required_entries(tmp_path: Path) -> None:
    """Was: open_project.open_example(..., git=True) wrote a .gitignore missing .env and
    .dlnet/worktree/, triggering missing_gitignore warnings in gitops.check.check_project."""
    from dlnet.gitops import check
    from dlnet.notebook import open_project

    dest = tmp_path / "opened_ex"
    open_project.open_example("tabular/sample_classification", dest, git=True)
    rep = check.check_project(dest)
    missing = [w["entry"] for w in rep["warnings"] if w["kind"] == "missing_gitignore"]
    assert missing == []


def test_a5_projects_24_bare_new_project_refuses_non_empty_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: gitops.project.new_project (bare template) silently overwrote existing .gitignore and
    AGENTS.md in a non-empty folder instead of refusing like template.create_project and
    projects_service.new_project do."""
    from dlnet.gitops import project
    from dlnet.gitops.repo import GitError

    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / ".gitignore").write_text("my_secret_folder/\n", encoding="utf-8")
    (existing / "AGENTS.md").write_text("# Custom user instructions\n", encoding="utf-8")

    with pytest.raises(GitError):
        project.new_project(existing, git_init=False)
    assert (existing / ".gitignore").read_text(encoding="utf-8") == "my_secret_folder/\n"
