"""An agent pinned to an experiment does the whole cycle: commit, train, validate, ask for the merge.

`dlnet_experiment` is the only way below the permission `full`: a chat agent has no shell there.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from exp_gate_fixtures import git, make_exp, make_project

from dlnet import cli, exp, exp_service, mcp_tools, service
from dlnet.exp import agents, work
from dlnet.gitops import guard
from dlnet.gitops import project as gproject
from dlnet.project import check as research_check

# stands in for the project's own script: one run per seed and the log row, as `finish_run` does;
# it reads its command line with the options of the real one (dlnet/project/skeleton.py, BUG-047)
TRAIN = """
import argparse, json, os, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("exp_id")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--device")
args = ap.parse_args()
exp_id = args.exp_id
if args.device == "broken":
    print("no such device"); raise SystemExit(3)
sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
for s in args.seeds:
    d = Path("runs") / exp_id / f"seed-{s}"; d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"id": exp_id, "seed": s, "commit": sha,
        "status": "done", "metrics": {"val_acc": 0.5}, "exp": os.environ.get("DLNET_EXP", "")}))
    print(f"{exp_id} seed {s} done")
log = Path("experiments/LOG.md"); log.write_text(log.read_text().replace("| planned |", "| done |"))
"""


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    root = make_project(tmp_path)
    git(root, "checkout", "-q", "main")
    (root / "scripts" / "train.py").write_text(TRAIN)
    git(root, "commit", "-qam", "train script")
    gproject.open_project(root)
    return root


@pytest.fixture
def started(gp) -> tuple[Path, str, Path]:
    got = exp.start(gp, "wider is better")
    return gp, got["id"], Path(got["abs_path"])


# ------------------------------------------------------------------------------------ commit


def test_commit_records_every_change_of_the_worktree_on_its_branch(started):
    root, exp_id, wt = started
    (wt / "a.txt").write_text("2")
    (wt / "src" / "new.py").write_text("x = 1\n")
    (wt / "runs").mkdir(exist_ok=True)
    (wt / "runs" / "junk.txt").write_text("ignored")
    main = git(root, "rev-parse", "main")
    out = exp.commit(root, exp_id, "  a wider\n network ")
    assert out["files"] == ["a.txt", "src/new.py"] and out["id"] == exp_id
    assert git(wt, "log", "-1", "--format=%s") == f"exp({exp_id}): a wider network"
    assert git(wt, "rev-parse", "HEAD") == out["sha"] and exp.status(root, exp_id)["dirty"] is False
    assert git(root, "rev-parse", "main") == main
    for n, given in enumerate((f"exp({exp_id}): said already", f"{exp_id}: said already")):
        (wt / "a.txt").write_text(f"again {n}")
        exp.commit(root, exp_id, given)
        assert git(wt, "log", "-1", "--format=%s") == f"exp({exp_id}): said already"


def test_commit_refuses_what_it_cannot_do_and_says_why(started):
    root, exp_id, wt = started
    with pytest.raises(exp.ExpError, match="nothing to commit"):
        exp.commit(root, exp_id, "x")
    (wt / "a.txt").write_text("2")
    with pytest.raises(exp.ExpError, match="needs a message"):
        exp.commit(root, exp_id, " \n ")
    branch = git(wt, "rev-parse", "--abbrev-ref", "HEAD")
    git(wt, "checkout", "-q", "--detach")
    with pytest.raises(exp.ExpError, match=f"not on its branch.*{branch}"):
        exp.commit(root, exp_id, "x")
    git(wt, "checkout", "-q", branch)
    hook = Path(git(root, "rev-parse", "--absolute-git-dir")) / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho the hook says no >&2\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(exp.ExpError, match="the hook says no"):
        exp.commit(root, exp_id, "x")
    git(root, "worktree", "remove", "--force", str(wt))
    with pytest.raises(exp.ExpError, match="dlnet exp update"):
        exp.commit(root, exp_id, "x")


def test_commit_refuses_an_open_merge(started):
    root, exp_id, wt = started
    (wt / "a.txt").write_text("experiment")
    exp.commit(root, exp_id, "a")
    (root / "a.txt").write_text("main")
    git(root, "commit", "-qam", "main changes the same line")
    assert exp.update(root, exp_id)["conflicts"] == ["a.txt"]
    with pytest.raises(exp.ExpError, match="merge in progress"):
        exp.commit(root, exp_id, "x")


# ------------------------------------------------------------------------------------ train


def test_train_runs_the_projects_script_in_the_worktree_and_says_what_is_next(started, capfd):
    root, exp_id, wt = started
    (wt / "a.txt").write_text("2")
    with pytest.raises(exp.ExpError, match="uncommitted changes.*a.txt.*commit"):
        exp.train(root, exp_id)
    exp.commit(root, exp_id, "wider")
    out = exp.train(root, exp_id)
    assert out["ok"] and out["returncode"] == 0 and [r["seed"] for r in out["runs"]] == [1, 2, 3]
    assert out["command"][1:] == ["scripts/train.py", exp_id]
    assert "commit" in out["next"] and "validate" in out["next"]
    assert f"{exp_id} seed 3 done" in capfd.readouterr().out
    run = json.loads((wt / "runs" / exp_id / "seed-1" / "run.json").read_text())
    assert run["exp"] == exp_id  # the runs know their experiment
    exp.commit(root, exp_id, "result")
    out = exp.train(root, exp_id, seeds="4,5", device="cpu", to_stderr=True)
    assert out["command"][1:] == [
        "scripts/train.py",
        exp_id,
        "--seeds",
        "4",
        "5",
        "--device",
        "cpu",
    ]
    got = capfd.readouterr()
    assert "seed 5 done" in got.err and "seed" not in got.out
    out = exp.train(root, exp_id, device="broken")
    assert not out["ok"] and out["returncode"] == 3 and "exit 3" in out["next"]


def test_train_refuses_a_second_training_a_missing_script_and_bad_seeds(started, monkeypatch):
    root, exp_id, wt = started
    with pytest.raises(exp.ExpError, match="seeds.*1,2,3"):
        exp.train(root, exp_id, seeds="1; rm -rf /")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=wt)
    try:
        with pytest.raises(exp.ExpError, match=rf"pid {proc.pid}: .*time.sleep"):
            exp.train(root, exp_id)
    finally:
        proc.kill()
        proc.wait()
    monkeypatch.setattr(work.gate, "project_python", lambda *a: (["/no/such/python"], "test"))
    with pytest.raises(exp.ExpError, match="/no/such/python"):
        exp.train(root, exp_id)
    git(wt, "rm", "-q", "scripts/train.py")
    git(wt, "commit", "-qm", "gone")
    with pytest.raises(exp.ExpError, match="scripts/train.py"):
        exp.train(root, exp_id)


def test_commit_and_train_on_the_command_line(started, monkeypatch, capsys, tmp_path):
    root, exp_id, wt = started
    (wt / "a.txt").write_text("2")
    assert cli.main(["exp", "commit", exp_id, "wider", "--repo", str(root)]) == 0
    assert "1 file" in capsys.readouterr().out
    report = tmp_path / "r.json"
    code = cli.main(["exp", "train", exp_id, "--repo", str(root), "--seeds", "1", "--device", "cpu",
                     "--report", str(report)])  # fmt: skip
    text = capsys.readouterr().out
    assert code == 0 and "next: " in text and json.loads(report.read_text())["ok"]
    git(wt, "commit", "-qam", "log")
    args = ["exp", "train", exp_id, "--repo", str(root), "--device", "broken", "--json"]
    assert cli.main(args) == 1
    assert json.loads(capsys.readouterr().out)["returncode"] == 3


# ------------------------------------------------------------------------------------ the MCP tool


def test_an_agent_commits_and_trains_through_the_tool_at_its_own_level(started, tmp_path):
    _, exp_id, wt = started
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=120)

    def call(**a):
        return svc.call("dlnet_experiment", {"id": exp_id, **a}, caller="accept_edits")

    try:
        (wt / "a.txt").write_text("2")
        with pytest.raises(service.ServiceError, match="uncommitted changes"):
            call(action="train")
        assert call(action="commit", message="wider")["files"] == ["a.txt"]
        out = call(action="check", wait=120)  # the tests and the project check, without a shell
        assert out["status"] == "succeeded" and out["report"]["ok"] and out["action"] == "check"
        with pytest.raises(service.ServiceError, match="message"):
            call(action="commit")
        out = call(action="train", seeds="1,2", wait=120)
        assert out["status"] == "succeeded" and out["report"]["ok"]
        assert [r["seed"] for r in out["report"]["runs"]] == [1, 2]
        assert any("seed 2 done" in line for line in out["log_tail"])
        assert call(action="commit", message="result")["files"] == ["experiments/LOG.md"]
        out = call(action="train", device="broken", wait=120)
        assert out["status"] == "failed" and out["report"]["returncode"] == 3
    finally:
        svc.close()


def test_a_training_job_keeps_the_callers_agent_session(started, tmp_path):
    root, exp_id, _ = started
    seen = {}

    class Jobs:
        ws = service.Workspace(tmp_path / "ws2")

        def submit(self, kind, argv, **kw):
            seen.update(kind=kind, argv=argv, **kw)

    exp_service.submit(Jobs(), root, "train", {"id": exp_id}, agent_level="approve_safe")
    assert seen["kind"] == "exp-train" and "--accept" not in seen["argv"]
    assert seen["env"] == {guard.AGENT_ENV: "1", guard.LEVEL_ENV: "approve_safe"}


# ------------------------------------------------------------------------------------ check


def test_check_runs_the_first_three_gate_steps_before_there_is_a_run(started):
    root, exp_id, wt = started
    (wt / "a.txt").write_text("2")
    report = exp.check(root, exp_id)
    assert report["ok"] is False and report["scope"] == "check"
    assert "uncommitted" in report["steps"][0]["message"]
    assert [s["status"] for s in report["steps"]] == ["failed", "skipped", "skipped"]
    exp.commit(root, exp_id, "wider")
    seen: list[str] = []
    report = exp.check(root, exp_id, exp.Options(progress=seen.append))
    assert report["ok"], report["steps"]
    assert [s["name"] for s in report["steps"]] == ["tree", "tests", "project_check"]
    assert [line.split(":")[0] for line in seen] == ["step 1/3", "step 2/3", "step 3/3"]
    assert report["verdict"] is None and report["message"] is None and report["needs"] == []


def test_check_is_not_a_validation_and_never_opens_the_merge(gp):
    exp_id, wt = make_exp(gp)  # finished, with a better result
    assert exp.check(gp, exp_id)["ok"]
    entry = exp.get(gp, exp_id)
    assert not entry.get("validations") and "last_validate" not in entry
    row = next(r for r in exp.rows(gp) if r["id"] == exp_id)
    assert "nothing was validated yet" in row["merge_ready"]
    assert exp.validate(gp, exp_id)["scope"] == "validate"
    (wt / "FAIL").write_text("x")
    exp.commit(gp, exp_id, "breaks the tests")
    seen = exp.get(gp, exp_id)["last_validate"]
    report = exp.check(gp, exp_id)
    assert report["ok"] is False and report["steps"][1]["status"] == "failed"
    assert exp.get(gp, exp_id)["last_validate"] == seen  # what the last validate saw stays


def test_the_check_command_says_what_comes_next(started, tmp_path, capsys):
    root, exp_id, wt = started
    file = tmp_path / "report.json"
    argv = ["exp", "check", exp_id, "--repo", str(root), "--report", str(file)]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert f"{exp_id}: ready to train: `dlnet exp train {exp_id}`" in text
    assert "3 project_check" in text and "verdict" not in text
    assert json.loads(file.read_text())["scope"] == "check"
    (wt / "a.txt").write_text("2")
    assert cli.main(argv) == 1
    text = capsys.readouterr().out
    assert "1 of 3 steps failed: fix it before training" in text


# ------------------------------------------------------------------------------------ who blocks


@pytest.mark.parametrize("command, idle", [
    ("claude -p --model sonnet", True),
    ("/opt/ai-tools/bin/claude", True),
    ("node /usr/lib/node_modules/.bin/codex exec", True),
    ("timeout 1500 agy --mode auto", True),
    ("/usr/bin/python3 -m dlnet mcp --stdio", True),
    ("/opt/DLNet/dlnet chat --exp E002", True),
    ("lgit mcp", True),
    ("npx -y @scope/some-mcp-server", True),
    ("nvim src/lab/model.py", True),
    ("/usr/bin/python3 -m dlnet exp train E002", False),
    ("python scripts/train.py E002 --penalty mcp", False),
    ("python -m lab.cli --name claude", False),
    ("python", False),
    ("", False),
])  # fmt: skip
def test_programs_that_only_sit_in_the_folder(command, idle):
    assert agents.is_idle(command) is idle


def test_the_line_after_start_gives_the_agent_the_level_it_needs(gp, capsys):
    assert cli.main(["exp", "start", "wider", "--repo", str(gp)]) == 0
    assert "--permission accept_edits" in capsys.readouterr().out


def test_project_check_says_what_is_wrong_in_words(gp, capsys):
    (gp / "requirements.lock").unlink()
    (gp / "data" / "more.csv").write_text("1\n")
    assert cli.main(["project", "check", "--repo", str(gp)]) == 1
    text = capsys.readouterr().out
    assert "error: lock_missing" in text and "requirements.lock" in text
    assert "warning: data_unlisted" in text and "more.csv" in text
    rep = {"ok": False, "errors": [{"kind": "k", "id": "E001", "state": "modified"}],
           "warnings": []}  # fmt: skip
    assert research_check.render(rep) == (
        "project check: FAILED (1 errors, 0 warnings)\n  error: k: E001, state modified"
    )


def test_close_still_waits_for_an_idle_program_because_the_folder_goes(gp, monkeypatch):
    exp_id, wt = make_exp(gp)
    one = {"pid": 7, "cwd": str(wt), "command": "claude -p " + "x" * 200}
    monkeypatch.setattr(agents, "scan_processes", lambda: [one])
    assert exp.validate(gp, exp_id)["ok"]
    with pytest.raises(exp.ExpError, match=r"process pid 7: claude -p x+\.\.\.\)"):
        exp.close(gp, exp_id, "no gain")
