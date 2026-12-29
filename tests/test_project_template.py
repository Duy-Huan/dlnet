"""The research project template: `dlnet project new|check|promote|exp new` and the helpers that
are copied into every generated project (`dlnet/project/`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dlnet import cli
from dlnet.cli_util import CliError
from dlnet.gitops.repo import GitError
from dlnet.project import check, experiments, explog, manifest, promote, runinfo, skeleton, template


def git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return res.stdout


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))


@pytest.fixture
def proj(tmp_path) -> Path:
    return Path(template.create_project("demo-lab", tmp_path / "work", git=True)["path"])


def commit_all(root: Path, msg: str = "wip") -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)


def kinds(rep: dict, bucket: str = "errors") -> list[str]:
    return [e["kind"] for e in rep[bucket]]


# ------------------------------------------------------------------------------------ explog


def test_log_roundtrip_keeps_text_and_escapes_pipes(tmp_path):
    log = tmp_path / "LOG.md"
    explog.new_log(log)
    log.write_text(log.read_text() + "\nNotes after the table.\n")
    explog.append_row(log, {"ID": "E001", "hypothesis": "a | b\nc", "config": "c.yaml"})
    rows = explog.read_rows(log)
    assert rows[0]["hypothesis"] == "a | b c"
    assert rows[0]["commit"] == "-" and list(rows[0]) == list(explog.COLUMNS)
    assert log.read_text().endswith("Notes after the table.\n")
    assert log.read_text().startswith("# Experiment log")
    row = explog.update_row(log, "E001", status="done", result="acc=1")
    assert row["status"] == "done" and explog.read_rows(log)[0]["result"] == "acc=1"


def test_merged_and_rejected_are_reserved_statuses(tmp_path):
    assert {"merged", "rejected"} <= set(explog.STATUSES)
    log = tmp_path / "LOG.md"
    explog.new_log(log)
    explog.append_row(log, {"ID": "E001"})
    for status in ("merged", "rejected"):
        assert explog.update_row(log, "E001", status=status)["status"] == status


def test_next_id_pads_and_continues():
    assert explog.next_id([]) == "E001"
    assert explog.next_id([{"ID": "E009"}, {"ID": "bad"}, {"ID": "E002"}]) == "E010"
    assert explog.next_id([{"ID": "E999"}]) == "E1000"


@pytest.mark.parametrize(
    "text, message",
    [
        ("no table here\n", "no table"),
        (
            "| ID | hypothesis | config | commit | data | result | mlflow | status |\ntext\n",
            "separator",
        ),
        ("| ID | hypothesis | config | commit | data | result | mlflow | status |\n", "separator"),
        ("| ID | x |\n", "not a table|no table"),
        ("|\n", "no table"),
        (explog.HEADER + "\n" + explog.SEPARATOR + "\n| E001 | cut off\n", "not a table row"),
    ],
)
def test_malformed_logs_are_refused(tmp_path, text, message):
    log = tmp_path / "LOG.md"
    log.write_text(text)
    with pytest.raises(explog.LogError, match=message):
        explog.read_rows(log)


def test_a_row_with_the_wrong_number_of_cells(tmp_path):
    log = tmp_path / "LOG.md"
    explog.new_log(log)
    log.write_text(log.read_text() + "| E001 | only | three |\n")
    with pytest.raises(explog.LogError, match="expected 8 cells"):
        explog.read_rows(log)


def test_log_update_and_append_errors(tmp_path):
    log = tmp_path / "LOG.md"
    explog.new_log(log)
    with pytest.raises(explog.LogError, match="bad experiment ID"):
        explog.append_row(log, {"ID": "X1"})
    explog.append_row(log, {"ID": "E001"})
    with pytest.raises(explog.LogError, match="already in the log"):
        explog.append_row(log, {"ID": "E001"})
    with pytest.raises(explog.LogError, match="unknown or fixed"):
        explog.update_row(log, "E001", ID="E002")
    with pytest.raises(explog.LogError, match="bad status"):
        explog.update_row(log, "E001", status="great")
    with pytest.raises(explog.LogError, match="not in the log"):
        explog.update_row(log, "E002", status="done")


# ---------------------------------------------------------------------------------- manifest


def test_manifest_hashes_verifies_and_digests(tmp_path):
    assert manifest.load(tmp_path) is None
    assert manifest.verify(tmp_path) == [{"kind": "manifest_missing", "path": "data/manifest.json"}]
    empty = manifest.digest(tmp_path)
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "a.bin").write_bytes(b"abc")
    (data / "sub" / "b.bin").write_bytes(b"xyz")
    (data / "README.md").write_text("ignored")
    (data / ".hidden").write_text("ignored")
    files = manifest.write(tmp_path)
    assert sorted(files) == ["a.bin", "sub/b.bin"] and files["a.bin"]["bytes"] == 3
    assert manifest.verify(tmp_path) == []
    assert manifest.digest(tmp_path) != empty
    (data / "a.bin").write_bytes(b"changed")
    (data / "sub" / "b.bin").unlink()
    (data / "new.bin").write_bytes(b"1")
    got = {(p["kind"], p["path"]) for p in manifest.verify(tmp_path)}
    assert got == {
        ("data_hash_mismatch", "data/a.bin"),
        ("data_missing", "data/sub/b.bin"),
        ("data_unlisted", "data/new.bin"),
    }


def test_manifest_command_line(tmp_path, capsys):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.bin").write_bytes(b"1")
    root = ["--root", str(tmp_path)]
    assert manifest.main(["update", *root]) == 0
    assert "1 file(s)" in capsys.readouterr().out
    assert manifest.main(["digest", *root]) == 0
    assert capsys.readouterr().out.strip() == manifest.digest(tmp_path)
    assert manifest.main(["verify", *root]) == 0
    (tmp_path / "data" / "x.bin").write_bytes(b"2")
    assert manifest.main(["verify", *root]) == 1
    assert "data_hash_mismatch: data/x.bin" in capsys.readouterr().out


# ----------------------------------------------------------------------------------- runinfo


def test_git_state_outside_and_inside_a_repository(tmp_path):
    assert runinfo.git_state(tmp_path / "nowhere")["git"] is False
    plain = tmp_path / "plain"
    plain.mkdir()
    assert runinfo.git_state(plain) == {"git": False, "commit": "", "dirty": True}
    git(plain, "init", "-q")  # a repository without a commit
    assert runinfo.git_state(plain)["git"] is False


def test_git_state_dirty_rules(proj):
    clean = runinfo.git_state(proj)
    assert clean["git"] and not clean["dirty"] and len(clean["commit"]) == 40
    (proj / "paper" / "figures" / "f.svg").write_text("<svg/>")  # outputs do not count
    explog.append_row(proj / runinfo.LOG, {"ID": "E001"})
    assert not runinfo.git_state(proj)["dirty"]
    (proj / "notes.txt").write_text("x")
    assert runinfo.git_state(proj)["dirty"]
    (proj / "notes.txt").unlink()
    git(proj, "mv", "AGENTS.md", "RULES.md")  # a rename is a change to the new path
    assert runinfo.git_state(proj)["dirty"]


def test_git_state_in_a_subfolder_and_without_git_binary(proj, monkeypatch):
    sub = proj / "sub"
    (sub / "paper").mkdir(parents=True)
    (sub / "experiments").mkdir()
    (sub / "paper" / "t.md").write_text("table")
    assert not runinfo.git_state(sub)["dirty"]
    (sub / "other.txt").write_text("x")
    assert runinfo.git_state(sub)["dirty"]

    def refuse(*_a, **_k):
        raise OSError("no git")

    monkeypatch.setattr(runinfo.subprocess, "run", refuse)
    assert runinfo.git_state(proj)["git"] is False


def test_a_run_refuses_the_package_of_another_checkout(tmp_path):
    package = Path(runinfo.__file__).resolve().parent.parent  # what Python imported here
    runinfo.check_code(tmp_path)  # a checkout without a copy of the package: nothing to compare
    own = tmp_path / "src" / package.name
    own.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="would not measure the code of this checkout") as info:
        runinfo.check_code(tmp_path)
    assert str(package) in str(info.value) and str(own) in str(info.value)


def test_config_loading_merges_and_validates(proj):
    exp = experiments.new_experiment(proj, "wider net")
    (proj / exp["config"]).write_text("id: E001\nmodel:\n  hidden: 64\ntrain:\n  epochs: 2\n")
    cfg = runinfo.load_config(proj, "E001")
    assert cfg["model"] == {"name": "mlp", "hidden": 64, "depth": 2} and cfg["train"]["epochs"] == 2
    assert cfg["train"]["lr"] == 0.001 and cfg["id"] == "E001"
    (proj / exp["config"]).write_text("")  # an empty experiment file is the base config
    assert runinfo.load_config(proj, "E001")["seeds"] == [1, 2, 3]
    with pytest.raises(ValueError, match="bad experiment ID"):
        runinfo.load_config(proj, "x")
    with pytest.raises(FileNotFoundError, match="no config for E009"):
        runinfo.load_config(proj, "E009")
    assert runinfo.deep_merge({"a": {"x": 1}, "b": 1}, {"a": {"y": 2}, "b": {"z": 3}}) == {
        "a": {"x": 1, "y": 2},
        "b": {"z": 3},
    }
    assert runinfo.config_digest({"a": 1, "b": 2}) == runinfo.config_digest({"b": 2, "a": 1})


def test_finish_run_and_add_metrics(proj):
    exp = experiments.new_experiment(proj, "baseline")
    cfg = {"seed": 1}
    state = {"git": True, "commit": "a" * 40, "dirty": False}
    info = runinfo.finish_run(proj, exp["id"], cfg=cfg, state=state, metrics={"val_acc": 0.5})
    row = explog.read_rows(proj / runinfo.LOG)[0]
    assert (row["commit"], row["result"], row["status"]) == ("a" * 12, "val_acc=0.5000", "done")
    assert row["data"] == info["data"][:12]
    runinfo.add_metrics(proj, exp["id"], {"test_acc": 0.25, "n": 3})
    assert (
        explog.read_rows(proj / runinfo.LOG)[0]["result"] == "val_acc=0.5000; test_acc=0.2500; n=3"
    )
    dirty = {"git": False, "commit": "", "dirty": True}
    runinfo.finish_run(proj, exp["id"], cfg=cfg, state=dirty, metrics={}, status="failed")
    row = explog.read_rows(proj / runinfo.LOG)[0]
    assert (row["commit"], row["result"], row["status"]) == ("none+dirty", "-", "failed")
    with pytest.raises(FileNotFoundError):
        runinfo.add_metrics(proj, "E007", {"x": 1})


def test_the_log_row_is_the_mean_over_the_seeds_of_one_commit(proj):
    exp = experiments.new_experiment(proj, "baseline")["id"]

    def run(seed, value, commit="a" * 40, status="done", **more):
        return runinfo.finish_run(
            proj, exp, cfg={"seed": seed}, state={"git": True, "commit": commit, "dirty": False},
            metrics={"val_acc": value, **more}, status=status, folder=runinfo.run_dir(proj, exp, seed))  # fmt: skip

    def result():
        return explog.read_rows(proj / runinfo.LOG)[0]["result"]

    run(9, 0.1, commit="b" * 40)  # trained from an older commit: not part of the mean
    run(8, 0.2, status="failed")
    run(1, 0.5, note="first")
    assert result() == "val_acc=0.5000; note=first"
    run(2, 0.7, note="second")
    assert result() == "val_acc=0.6000; seeds=2"  # a text is not averaged
    runinfo.add_metrics(proj, exp, {"test_acc": 0.4}, folder=runinfo.run_dir(proj, exp, 1))
    assert result() == "val_acc=0.6000; seeds=2"  # test_acc: only when every seed has it
    runinfo.add_metrics(proj, exp, {"test_acc": 0.2}, folder=runinfo.run_dir(proj, exp, 2))
    assert result() == "val_acc=0.6000; test_acc=0.3000; seeds=2"
    assert (proj / "runs" / exp / "seed-2" / "run.json").is_file()


def test_what_a_seed_is_called_on_mlflow(proj, tmp_path):
    state = {"git": True, "commit": "0123456789abcdef", "dirty": True}
    got = runinfo.mlflow_run(proj, {"id": "E003", "seed": 2}, state)
    assert got["name"] == "E003-seed-2" and got["experiment"] == f"{proj.name}/E003"
    assert got["tags"]["dlnet.commit"] == "0123456789ab+dirty" and got["tags"]["dlnet.seed"] == 2
    assert runinfo.project_name(tmp_path) == tmp_path.name  # no project file
    (tmp_path / runinfo.PROJECT_FILE).write_text("just text\n")
    assert runinfo.project_name(tmp_path) == tmp_path.name


def test_the_config_and_the_mlflow_page_of_a_run_are_kept(proj):
    folder = runinfo.run_dir(proj, "E001", 1)
    folder.mkdir(parents=True)
    runinfo.write_config(folder, {"id": "E001", "train": {"lr": 0.01}})
    assert json.loads((folder / "config.yaml").read_text())["train"] == {"lr": 0.01}
    experiments.new_experiment(proj, "a")
    page = "http://box:5000/#/experiments/7"
    done = {"cfg": {"seed": 1}, "state": runinfo.git_state(proj), "metrics": {"val_acc": 0.5}}
    runinfo.finish_run(proj, "E001", folder=folder, mlflow=f"{page}/runs/abc", **done)
    assert json.loads((folder / "run.json").read_text())["mlflow"] == f"{page}/runs/abc"
    assert explog.read_rows(proj / runinfo.LOG)[0]["mlflow"] == page  # every seed is there
    runinfo.finish_run(proj, "E001", folder=folder, **done)
    assert explog.read_rows(proj / runinfo.LOG)[0]["mlflow"] == "-"


def test_seeds_of_a_config():
    assert runinfo.seeds_of({"seeds": [1, 2, 3], "seed": 9}) == [1, 2, 3]
    assert runinfo.seeds_of({"seed": 7}) == [7] and runinfo.seeds_of({}) == [0]
    with pytest.raises(ValueError, match="listed twice"):
        runinfo.seeds_of({"seeds": [1, 1]})


def test_a_dirty_run_of_one_seed_is_found_by_the_check(proj):
    folder = proj / "runs" / "E001" / "seed-2"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text('{"dirty": true}')
    found = [e for e in check.check_research(proj)["errors"] if e["kind"] == "run_dirty"]
    assert [e["id"] for e in found] == ["E001"]


# ------------------------------------------------------------------------------ the template


def test_package_names():
    assert template.package_name("Demo Lab-2") == "demo_lab_2"
    assert template.package_name("2fast") == "p_2fast"
    assert template.package_name("class") == "p_class"
    with pytest.raises(ValueError, match="cannot make a package name"):
        template.package_name("---")


def test_new_project_has_the_whole_layout(tmp_path):
    res = template.create_project("Demo Lab", tmp_path)
    root = Path(res["path"])
    assert res["package"] == "demo_lab" and res["git"] is None and res["github"] is None
    for rel in (
        "pyproject.toml",
        "src/demo_lab/__init__.py",
        "src/demo_lab/data.py",
        "src/demo_lab/models/__init__.py",
        "src/demo_lab/losses.py",
        "src/demo_lab/metrics.py",
        "src/demo_lab/lib/explog.py",
        "src/demo_lab/lib/manifest.py",
        "src/demo_lab/lib/runinfo.py",
        "configs/base.yaml",
        "configs/exp/.gitkeep",
        "data/README.md",
        "data/manifest.json",
        "splits/splits.json",
        "notebooks/.gitkeep",
        "scripts/train.py",
        "scripts/eval.py",
        "scripts/make_figures.py",
        "tests/test_smoke.py",
        "experiments/LOG.md",
        "paper/figures/.gitkeep",
        "paper/tables/.gitkeep",
        "requirements.lock",
        "AGENTS.md",
        "CLAUDE.md",
        ".agents/memory.md",
        ".gitignore",
        ".gitattributes",
        "dlnet.project.yaml",
    ):
        assert (root / rel).exists(), rel
    assert (root / "runs").is_dir()
    assert (root / "CLAUDE.md").read_text() == (root / "AGENTS.md").read_text() or (
        root / "CLAUDE.md"
    ).is_symlink()
    ignore = (root / ".gitignore").read_text().splitlines()
    assert {"runs/", "data/*", "!data/manifest.json", ".dlnet/worktrees/"} <= set(ignore)
    assert "data/" not in ignore
    assert "filter=lfs" in (root / ".gitattributes").read_text()
    assert "demo_lab" in (root / "pyproject.toml").read_text()
    assert "__PKG__" not in "".join(p.read_text() for p in root.rglob("*.py"))
    assert explog.read_rows(root / "experiments" / "LOG.md") == []
    cfg = json.loads(
        json.dumps(__import__("dlnet.gitops.project", fromlist=["x"]).read_config(root))
    )
    assert cfg["template"] == "research" and cfg["package"] == "demo_lab"
    reg = json.loads(Path(os.environ["DLNET_PROJECTS_FILE"]).read_text())
    assert reg[0]["name"] == "Demo Lab"


def test_lib_copies_are_the_dlnet_modules(proj):
    for module in ("explog", "manifest", "runinfo"):
        copy = proj / "src" / "demo_lab" / "lib" / f"{module}.py"
        assert copy.read_text() == Path(runinfo.__file__).with_name(f"{module}.py").read_text()


def test_lock_lists_installed_versions_and_notes_missing(monkeypatch):
    text = template.lock_text()
    assert "pytest==" in text and text.startswith("# Environment recorded")

    def missing(dist):
        raise template.importlib.metadata.PackageNotFoundError(dist)

    monkeypatch.setattr(template.importlib.metadata, "version", missing)
    assert "# torch: not installed" in template.lock_text()


def test_claude_link_falls_back_to_an_import_line(tmp_path, monkeypatch):
    def refuse(*_a, **_k):
        raise OSError("no symlinks")

    monkeypatch.setattr(template.os, "symlink", refuse)
    root = Path(template.create_project("plain", tmp_path)["path"])
    assert (root / "CLAUDE.md").read_text() == "@AGENTS.md\n"
    assert not (root / "CLAUDE.md").is_symlink()


def test_claude_link_is_a_symlink(tmp_path):
    root = Path(template.create_project("linked", tmp_path)["path"])
    assert (root / "CLAUDE.md").is_symlink() and os.readlink(root / "CLAUDE.md") == "AGENTS.md"


def test_new_project_refuses_a_busy_folder(tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x").write_text("1")
    with pytest.raises(ValueError, match="not empty"):
        template.create_project("taken", tmp_path)
    (tmp_path / "empty").mkdir()  # an empty folder is fine
    assert template.create_project("empty", tmp_path)["name"] == "empty"


def test_new_project_with_git_and_a_linked_remote(tmp_path):
    res = template.create_project("g", tmp_path, github="me/g")
    root = Path(res["path"])
    assert res["git"]["branch"] == "dev" and res["github"]["linked"] is True
    assert git(root, "remote", "get-url", "origin").strip() == "https://github.com/me/g.git"
    assert git(root, "log", "--format=%s", "main").startswith("Initial commit")
    ls = git(root, "ls-files").splitlines()
    assert "data/manifest.json" in ls and "data/README.md" in ls and "experiments/LOG.md" in ls


def test_a_fresh_project_passes_the_check(proj):
    rep = check.check_all(proj)
    assert rep["ok"], rep["errors"]
    assert rep["experiments"] == 0 and "missing_gitignore" not in kinds(rep, "warnings")


# ------------------------------------------------------------------------------ experiments


def test_exp_new_allocates_ids_and_writes_config_and_row(proj):
    a = experiments.new_experiment(proj, "  Wider   layers help \n")
    b = experiments.new_experiment(proj, "Dropout: hurts | maybe")
    assert (a["id"], b["id"]) == ("E001", "E002") and a["hypothesis"] == "Wider layers help"
    text = (proj / "configs" / "exp" / "E002.yaml").read_text()
    assert text.startswith('id: E002\nhypothesis: "Dropout: hurts | maybe"\n')
    rows = explog.read_rows(proj / "experiments" / "LOG.md")
    assert [r["ID"] for r in rows] == ["E001", "E002"]
    assert rows[1]["hypothesis"] == "Dropout: hurts | maybe" and rows[1]["status"] == "planned"
    assert rows[1]["config"] == "configs/exp/E002.yaml" and rows[1]["commit"] == "-"
    lab = experiments.new_experiment(proj, "from a lab", lab="notebooks/x")
    assert 'lab: "notebooks/x"' in (proj / lab["config"]).read_text()


def test_exp_new_errors(proj, tmp_path):
    with pytest.raises(ValueError, match="hypothesis is empty"):
        experiments.new_experiment(proj, "  ")
    with pytest.raises(ValueError, match="not a research project"):
        experiments.new_experiment(tmp_path, "x")
    (proj / "configs" / "exp" / "E001.yaml").write_text("id: E001\n")
    with pytest.raises(ValueError, match="E001 is not in the log"):
        experiments.new_experiment(proj, "collides")


# ----------------------------------------------------------------------------------- check


def finish(proj: Path, exp_id: str = "E001", **state) -> None:
    st = {**runinfo.git_state(proj), **state}
    runinfo.finish_run(proj, exp_id, cfg={}, state=st, metrics={"val_acc": 0.9})


def test_check_configs_must_be_committed(proj):
    exp = experiments.new_experiment(proj, "h")
    rep = check.check_all(proj)
    assert not rep["ok"] and kinds(rep) == ["config_not_committed"]
    assert rep["errors"][0]["state"] == "untracked" and rep["errors"][0]["id"] == "E001"
    commit_all(proj)
    assert check.check_all(proj)["ok"]
    (proj / exp["config"]).write_text("id: E001\nseed: 5\n")
    err = check.check_all(proj)["errors"][0]
    assert (err["kind"], err["state"]) == ("config_not_committed", "modified")
    (proj / exp["config"]).unlink()
    assert kinds(check.check_all(proj)) == ["config_missing"]


def test_check_clean_run_passes_and_dirty_or_unknown_commits_fail(proj):
    experiments.new_experiment(proj, "h")
    commit_all(proj)
    finish(proj)
    assert check.check_all(proj)["ok"]
    finish(proj, dirty=True)
    rep = check.check_all(proj)
    assert sorted(kinds(rep)) == ["run_dirty", "run_dirty"]  # the log row and runs/E001/run.json
    finish(proj, commit="")
    assert kinds(check.check_all(proj)).count("run_commit_missing") == 1
    finish(proj, commit="deadbeef" * 5)
    assert kinds(check.check_all(proj)).count("run_commit_unknown") == 1


def test_check_accepts_merged_and_rejected_and_refuses_unknown_status(proj):
    experiments.new_experiment(proj, "h")
    commit_all(proj)
    finish(proj)
    for status in ("merged", "rejected"):
        explog.update_row(proj / runinfo.LOG, "E001", status=status)
        assert check.check_all(proj)["ok"]
    log = proj / runinfo.LOG
    log.write_text(log.read_text().replace("rejected", "great"))
    rep = check.check_all(proj)
    assert kinds(rep) == ["log_bad_status"] and rep["errors"][0]["status"] == "great"


def test_check_planned_and_abandoned_rows_need_no_commit(proj):
    experiments.new_experiment(proj, "h")
    experiments.new_experiment(proj, "g")
    explog.update_row(proj / runinfo.LOG, "E002", status="abandoned")
    commit_all(proj)
    assert check.check_all(proj)["ok"]


def test_check_data_manifest(proj):
    (proj / "data" / "x.bin").write_bytes(b"1")
    rep = check.check_all(proj)
    assert rep["ok"] and kinds(rep, "warnings").count("data_unlisted") == 1
    manifest.write(proj)
    experiments.new_experiment(proj, "h")
    commit_all(proj)
    finish(proj)
    assert check.check_all(proj)["ok"]
    (proj / "data" / "x.bin").write_bytes(b"2")
    assert kinds(check.check_all(proj)) == ["data_hash_mismatch"]
    (proj / "data" / "x.bin").unlink()
    assert kinds(check.check_all(proj)) == ["data_missing"]
    (proj / "data" / "manifest.json").unlink()
    assert "manifest_missing" in kinds(check.check_all(proj))


def test_check_warns_when_data_changed_since_a_run(proj):
    experiments.new_experiment(proj, "h")
    commit_all(proj)
    finish(proj)
    (proj / "data" / "x.bin").write_bytes(b"1")
    manifest.write(proj)
    rep = check.check_all(proj)
    assert rep["ok"] and kinds(rep, "warnings").count("data_changed") == 1


def test_check_lock_file(proj):
    (proj / "requirements.lock").unlink()
    assert kinds(check.check_all(proj)) == ["lock_missing"]


def test_check_splits(proj):
    spec_path = proj / "splits" / "splits.json"
    spec = json.loads(spec_path.read_text())

    def put(**fields):
        spec_path.write_text(json.dumps({**spec, **fields}))
        commit_all(proj)

    put(seed="x")
    assert kinds(check.check_all(proj)) == ["splits_invalid"]
    spec_path.write_text("{not json")
    assert "splits_invalid" in kinds(check.check_all(proj))
    put(fractions={"train": 0.5})
    assert kinds(check.check_all(proj)) == ["splits_invalid"]
    idx = {"train": [0], "val": [1], "test": [2]}
    put(indices=idx, indices_sha256="0" * 64)
    assert kinds(check.check_all(proj)) == ["splits_hash_mismatch"]
    import hashlib

    good = hashlib.sha256(json.dumps(idx, sort_keys=True).encode()).hexdigest()
    put(indices=idx, indices_sha256=good)
    assert check.check_all(proj)["ok"]
    spec_path.write_text(json.dumps({**spec, "seed": 7}))  # changed after it was fixed
    err = check.check_all(proj)["errors"][0]
    assert (err["kind"], err["state"]) == ("splits_not_committed", "modified")
    git(proj, "checkout", "--", "splits")
    (proj / "splits" / "extra.json").write_text("{}")
    assert check.check_all(proj)["errors"][0]["state"] == "untracked"
    (proj / "splits" / "extra.json").unlink()
    spec_path.unlink()
    assert kinds(check.check_all(proj)) == ["splits_missing"]


def test_check_log_problems(proj):
    experiments.new_experiment(proj, "h")
    (proj / "configs" / "exp" / "E007.yaml").write_text("id: E007\n")  # no row
    commit_all(proj)
    rep = check.check_all(proj)
    assert rep["ok"] and kinds(rep, "warnings") == ["config_without_row"]
    log = proj / runinfo.LOG
    log.write_text(log.read_text() + log.read_text().splitlines()[-1] + "\n")  # duplicate row
    commit_all(proj)
    assert kinds(check.check_all(proj)) == ["log_duplicate_id"]
    log.write_text("no table\n")
    rep = check.check_research(proj)
    assert kinds(rep) == ["log_malformed"] and rep["experiments"] == 0
    log.unlink()
    assert check.check_research(proj)["errors"][0]["kind"] == "log_malformed"
    assert not check.is_research_project(proj)


def test_check_all_on_a_plain_repository_is_the_generic_check(tmp_path):
    from dlnet.gitops import project as gp

    gp.new_project(tmp_path / "plain", registry=tmp_path / "r.json")
    rep = check.check_all(tmp_path / "plain")
    assert rep["ok"] and "experiments" not in rep


def test_check_outside_a_repository_is_an_error(tmp_path):
    (tmp_path / "x").mkdir()
    with pytest.raises(GitError):
        check.check_all(tmp_path / "x")


# ----------------------------------------------------------------------------------- promote


def make_lab(base: Path) -> Path:
    lab = base / "lab"
    lab.mkdir()
    (lab / "example.py").write_text("# %%\nprint(1)\n")
    (lab / "README.md").write_text("lab")
    (lab / "dlnet.project.yaml").write_text("name: My Lab\nexample_id: tabular/x\n")
    (lab / "AGENTS.md").write_text("skip me")
    (lab / "weights.pt").write_bytes(b"0")
    (lab / "data").mkdir()
    (lab / "data" / "big.npz").write_bytes(b"0")
    return lab


def test_promote_copies_the_lab_and_is_idempotent(proj, tmp_path):
    lab = make_lab(tmp_path)
    first = promote.promote_lab(proj, lab)
    assert first == {
        "id": "E001",
        "folder": "notebooks/my_lab",
        "created": True,
        "updated": ["README.md", "example.py"],
    }
    dest = proj / "notebooks" / "my_lab"
    assert sorted(p.name for p in dest.iterdir()) == ["PROMOTED.json", "README.md", "example.py"]
    rows = explog.read_rows(proj / runinfo.LOG)
    assert len(rows) == 1 and "tabular/x" in rows[0]["hypothesis"]
    assert 'lab: "notebooks/my_lab"' in (proj / rows[0]["config"]).read_text()
    snapshot = {p.name: p.read_bytes() for p in dest.iterdir()}
    again = promote.promote_lab(proj, lab)
    assert again == {**first, "created": False, "updated": []}
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == snapshot
    assert len(explog.read_rows(proj / runinfo.LOG)) == 1
    (lab / "example.py").write_text("# %%\nprint(2)\n")
    (dest / "README.md").unlink()  # a deleted copy is restored
    third = promote.promote_lab(proj, lab)
    assert third["updated"] == ["README.md", "example.py"] and third["id"] == "E001"
    assert (dest / "example.py").read_text().endswith("print(2)\n")
    assert len(explog.read_rows(proj / runinfo.LOG)) == 1


def test_promote_uses_the_folder_name_without_a_project_file(proj, tmp_path):
    lab = tmp_path / "Plain Lab"
    lab.mkdir()
    (lab / "example.py").write_text("x = 1\n")
    res = promote.promote_lab(proj, lab)
    assert res["folder"] == "notebooks/plain_lab"
    assert "example" not in explog.read_rows(proj / runinfo.LOG)[0]["hypothesis"].split("(")[-1]


def test_promote_errors(proj, tmp_path):
    with pytest.raises(ValueError, match="not a lab folder"):
        promote.promote_lab(proj, tmp_path)
    lab = make_lab(tmp_path)
    with pytest.raises(ValueError, match="not a research project"):
        promote.promote_lab(tmp_path / "nowhere", lab)
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / "example.py").write_text("x")
    (odd / "dlnet.project.yaml").write_text('name: "***"\n')
    with pytest.raises(ValueError, match="cannot make a folder name"):
        promote.promote_lab(proj, odd)


# -------------------------------------------------------------------------------------- CLI


def run_cli(capsys, *argv: str) -> tuple[int, str]:
    code = cli.main(["project", *argv])
    return code, capsys.readouterr().out


def test_cli_new_research_check_exp_and_promote(tmp_path, capsys):
    dest = tmp_path / "parent"
    code, out = run_cli(capsys, "new", "thesis", "--dest", str(dest), "--git", "--json")
    root = dest / "thesis"
    assert code == 0 and json.loads(out)["package"] == "thesis"
    code, out = run_cli(capsys, "check", "--repo", str(root), "--json")
    assert code == 0 and json.loads(out)["experiments"] == 0
    code, out = run_cli(capsys, "exp", "new", "Does depth help?", "--repo", str(root))
    assert code == 0 and out.startswith("E001: configs/exp/E001.yaml")
    code, out = run_cli(capsys, "check", "--repo", str(root))
    assert code == 1 and "FAILED" in out
    lab = make_lab(tmp_path)
    code, out = run_cli(capsys, "promote", str(lab), "--repo", str(root))
    assert code == 0 and "promoted notebooks/my_lab as E002 (2 file(s))" in out
    code, out = run_cli(capsys, "promote", str(lab), "--repo", str(root))
    assert "already promoted" in out


def test_cli_new_research_text_and_template_flag(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out = run_cli(capsys, "new", "alpha", "--template", "research")
    assert code == 0 and "created research project alpha" in out and "pip install -e ." in out
    assert (tmp_path / "alpha" / "experiments" / "LOG.md").is_file()
    code, out = run_cli(capsys, "new", "gamma")  # research is the default template
    assert code == 0 and "created research project gamma" in out
    code, out = run_cli(capsys, "new", "beta", "--template", "bare", "--no-git")
    assert code == 0 and "created project beta" in out and "(branch none)" in out
    assert not (tmp_path / "beta" / "experiments").exists()
    # --dest, --git and --github never pick the template: bare stays bare
    code, out = run_cli(capsys, "new", "delta", "--template", "bare", "--dest", "x", "--git")
    assert code == 0 and "created project delta" in out
    assert not (tmp_path / "delta" / "experiments").exists()


def test_cli_project_usage_errors(tmp_path, capsys):
    with pytest.raises(CliError, match="project name"):
        cli.main(["project", "new", "--template", "research"])
    with pytest.raises(CliError, match="only action is `new`"):
        cli.main(["project", "exp", "list"])
    with pytest.raises(CliError, match="hypothesis"):
        cli.main(["project", "exp", "new"])
    with pytest.raises(CliError, match="lab folder"):
        cli.main(["project", "promote"])
    with pytest.raises(CliError, match="not empty") as exc:
        (tmp_path / "x").mkdir()
        (tmp_path / "x" / "f").write_text("1")
        cli.main(["project", "new", "x", "--dest", str(tmp_path)])
    assert exc.value.error_id == "E-GITOPS"


def test_gitops_check_accepts_data_star_as_the_data_ignore(tmp_path):
    from dlnet.gitops import check as gcheck

    (tmp_path / ".gitignore").write_text("data/*\nruns/\n__pycache__/\n.env\n.dlnet/worktree/\n")
    assert gcheck._missing_gitignore(tmp_path) == []
    (tmp_path / ".gitignore").write_text("runs/\n")
    assert "data/" in gcheck._missing_gitignore(tmp_path)


def test_skeleton_fills_every_token():
    files = skeleton.files("pk", "Name", "9.9")
    assert not [p for p, t in files.items() if "__PKG__" in t or "__NAME__" in t or "__FUNC__" in t]
    assert (
        "9.9" in files[".agents/memory.md"]
        and "from pk.cli import train_main" in files["scripts/train.py"]
    )


# --------------------------------------------------------------------------------------- e2e


def test_generated_code_never_imports_dlnet(tmp_path):
    root = Path(template.create_project("free", tmp_path)["path"])
    for path in [*root.rglob("*.py")]:
        text = path.read_text()
        assert "import dlnet" not in text and "from dlnet" not in text, path
    assert "dlnet" not in (root / "pyproject.toml").read_text()


@pytest.mark.e2e
def test_generated_project_tests_pass_without_dlnet(tmp_path):
    """`pip install -e .` in a fresh venv, then the project's own pytest under `python -I`."""
    root = Path(template.create_project("e2e-lab", tmp_path)["path"])
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    py = str(venv / "bin" / "python")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    subprocess.run(
        [py, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"],
        cwd=root,
        env=env,
        check=True,
    )
    res = subprocess.run(
        [py, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        check=False,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
