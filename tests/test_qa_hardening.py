"""The seven changes asked for in the review of milestone 1 (the first real run on the Toolbx).

1. the QA runs as the owner, not as the root that `podman exec` gives in a Toolbx container
2. a process of another container (they share the host's process ids) is not the owner's
3. the scrubber matches whole words and four-octet addresses only
4. a FAIL is never hidden by a BLOCKED in the exit code
5. an agent login is copied without its refresh token, for a limited time, and removed again
6. paths that change by themselves while no QA runs are reported and ignored, never ~/.dlnet
7. the summary lists the SKIPPED rows by reason
"""

import base64
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(ROOT / "qa"),
    str(ROOT / "qa" / "matrix"),
    str(ROOT / "qa" / "matrix" / "support"),
]

import agent_creds
import checklist_gen as cg
import guard
import release_qa as rq
import results as qres
import run_matrix as rm
import run_scenarios as rs
from test_qa_installed import OWNER, Recorder, assert_owner_untouched, make_sc
from test_qa_release import Scripted, args_of, ctx_of, doc_of


@pytest.fixture(autouse=True)
def no_noise_wait(monkeypatch):
    monkeypatch.setattr(rq, "NOISE_SECONDS", 0)


# ------------------------------------------------------------------ 1. the owner, not root


class Accounts:
    """A container with users: `podman exec --user NAME ... id -u / getent passwd`."""

    USERS: ClassVar[dict] = {
        "alice": (1000, "/home/alice"),
        "toor": (0, "/toor"),
        "root": (0, "/root"),
    }

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, timeout=600, inp=None):
        self.calls.append(list(cmd))
        user = cmd[cmd.index("--user") + 1] if "--user" in cmd else "root"
        if user not in self.USERS:
            return 126, f"unable to find user {user}"
        uid, home = self.USERS[user]
        script = cmd[-1]
        return 0, (str(uid) if "id -u" in script and "getent" not in script else home) + "\n"


def test_the_account_is_the_user_who_runs_the_script_and_never_root_by_accident():
    run = Accounts()
    acct = guard.resolve_account(run, "ai-agents", None, "alice")
    assert (acct.name, acct.uid, acct.home) == ("alice", 1000, "/home/alice") and acct.non_root
    assert all(
        c[c.index("--user") + 1] == "alice" for c in run.calls
    )  # even the lookup runs as them
    with pytest.raises(guard.AccountError, match="no user 'bob'.*--user"):
        guard.resolve_account(run, "ai-agents", "bob", "alice")
    with pytest.raises(guard.AccountError, match="no user 'carol'.*--user NAME"):
        guard.resolve_account(
            run, "ai-agents", None, "carol"
        )  # the host user is not in the container
    with pytest.raises(guard.AccountError, match="uid 0.*--user root"):
        guard.resolve_account(run, "ai-agents", None, "toor")  # uid 0 by another name
    with pytest.raises(guard.AccountError, match="uid 0"):
        guard.resolve_account(run, "ai-agents", "toor", "alice")
    root = guard.resolve_account(run, "ai-agents", "root", "alice")  # explicitly asked for
    assert root.uid == 0 and not root.non_root


def test_every_exec_names_the_user_and_their_home():
    acct = guard.Account("alice", 1000, "/home/alice")
    argv = guard.exec_argv("ai-agents", acct, "echo hi")
    assert argv[:2] == ["podman", "exec"] and argv[-3:] == ["bash", "-lc", "echo hi"]
    assert (
        argv[argv.index("--user") + 1] == "alice"
        and argv[argv.index("--workdir") + 1] == "/home/alice"
    )
    assert "HOME=/home/alice" in argv
    assert guard.exec_argv("c", None, "x") == ["podman", "exec", "c", "bash", "-lc", "x"]


def test_the_whole_installed_run_executes_as_the_owner(monkeypatch, tmp_path):
    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    monkeypatch.setattr(
        rm, "load_matrix", lambda: {"scenarios": [make_sc(id="CLI-doctor", group="CLI")]}
    )
    monkeypatch.setattr(
        rm.guard, "resolve_account", lambda *a, **k: guard.Account("alice", 1000, "/home/alice")
    )
    assert (
        rm.main(
            [
                "--target",
                "installed",
                "--container",
                OWNER,
                "--select",
                "CLI-doctor",
                "--report-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    execs = [c for c in r.calls if c[1] == "exec" and OWNER in c]
    assert execs and all(
        c[c.index("--user") + 1] == "alice" and c[c.index("--workdir") + 1] == "/home/alice"
        for c in execs
    )
    assert [c for c in r.calls if c[1] == "cp"]  # uploads are copies, they have no user
    assert "QA_NONROOT=1" in " ".join(c[-1] for c in execs)
    assert_owner_untouched(r)


def test_a_root_account_is_refused_by_the_runners(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rs, "sh", Accounts())
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    monkeypatch.setattr(rm.getpass, "getuser", lambda: "toor")
    assert (
        rm.main(
            [
                "--target",
                "installed",
                "--container",
                OWNER,
                "--select",
                "CLI-doctor",
                "--report-dir",
                str(tmp_path),
            ]
        )
        == 2
    )
    assert "uid 0" in capsys.readouterr().err
    monkeypatch.setattr(rq.getpass, "getuser", lambda: "toor")
    real_lock = guard.ContainerLock
    monkeypatch.setattr(guard, "ContainerLock", lambda c, rl=real_lock: rl(c, tmp_path))
    monkeypatch.setattr(rq.shutil, "which", lambda n: "/usr/bin/podman")
    assert rq.main(["--work", str(tmp_path / "w"), "--container", OWNER]) == 2
    assert "uid 0" in capsys.readouterr().err and not (tmp_path / "w" / "state.json").exists()


def test_the_report_says_non_root_and_never_the_name():
    d = doc_of()
    assert d["run"]["host"]["account"] in ("non-root", "root")
    assert qres.host_facts("", 4, 0, "", non_root=True)["account"] == "non-root"
    assert qres.host_facts("", 4, 0, "", non_root=False)["account"] == "root"
    bad = doc_of()
    del bad["run"]["host"]["account"]
    assert "run.host.account missing" in qres.validate(bad)


def test_the_installed_target_uploads_files_the_user_can_delete(tmp_path, monkeypatch):
    """podman cp may leave root-owned files: they go into a folder the user made, flat, no caches."""
    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    src = tmp_path / "support"
    (src / "__pycache__").mkdir(parents=True)
    (src / "__pycache__" / "x.pyc").write_text("c")
    (src / "lib.py").write_text("x = 1")
    t = rm.InstalledTarget(OWNER, run_id="u1", account=guard.Account("alice", 1000, "/home/alice"))
    t.start({})
    t.upload(src, t.support_in)
    cps = [c for c in r.calls if c[1] == "cp"]
    assert cps and all(not c[2].endswith("support") for c in cps)  # contents, not the folder itself
    staged = Path(cps[0][2].removesuffix("/."))
    assert staged.name != "support" or not (staged / "__pycache__").exists()
    mk = [c[-1] for c in r.calls if c[1] == "exec" and f"mkdir -p {t.support_in}" in c[-1]]
    assert mk, "the user makes the folder first, so it is theirs"


# ------------------------------------------------------------------ 2. foreign processes


def fake_proc(tmp_path, entries, self_id):
    """A /proc: `entries` = [(pid, argv, container id or None)]; `self_id` the id of this script."""
    root = tmp_path / "proc"
    (root / "self").mkdir(parents=True)
    (root / "self" / "cgroup").write_text(
        f"0::/user.slice/libpod-{self_id}.scope\n" if self_id else "0::/\n"
    )
    for pid, argv, cid in entries:
        d = root / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "cgroup").write_text(
            f"0::/machine.slice/libpod-{cid}.scope\n" if cid else "0::/user.slice/x\n"
        )
        os.symlink(f"/usr/bin/{argv[0]}", d / "exe")
    return root


def owner_list(root):
    r = subprocess.run(
        ["bash", "-c", guard.owner_script()],
        capture_output=True,
        text=True,
        env={**os.environ, "QA_PROC": str(root)},
        check=False,
    )
    return guard.parse_owner_processes(r.stdout), r.stderr


A, B = "a" * 64, "b" * 64


def test_only_the_processes_of_this_container_are_the_owners(tmp_path):
    root = fake_proc(
        tmp_path,
        [
            (11, ["dlnet", "ui"], A),
            (12, ["dlnet", "ui"], B),
            (13, ["dlnet", "trial"], None),
            (14, ["bash", "-c", "x"], A),
        ],
        A,
    )
    procs, err = owner_list(root)
    assert [p["pid"] for p in procs] == [11], (procs, err)  # B is a QA container, None is the host
    # a private cgroup namespace: this script sees no id, so nothing can be told apart and nothing is skipped
    root = fake_proc(tmp_path / "p2", [(21, ["dlnet", "ui"], A), (22, ["dlnet", "serve"], B)], None)
    assert [p["pid"] for p in owner_list(root)[0]] == [21, 22]


def test_the_real_proc_still_works():
    r = subprocess.run(
        [
            "bash",
            "-c",
            "bash -c 'exec -a dlnet sleep 30' & p=$!; sleep 0.5; "
            + guard.owner_script()
            + "; kill $p",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert any(p["command"].startswith("dlnet") for p in guard.parse_owner_processes(r.stdout)), (
        r.stderr
    )


def test_a_process_of_another_container_does_not_stop_the_update(tmp_path):
    out = "11\tui\tdlnet\n"  # what the script prints for the owner's own dashboard only
    ctx, _run = ctx_of(tmp_path, [("dlnet --version", 0, "dlnet 2.14.0"), ("/proc", 0, out)])
    assert rq.stage_update(ctx).state == qres.BLOCKED
    assert guard.owner_script().count("libpod-") >= 1 and "QA_PROC" in guard.owner_script()


def test_the_row_helpers_that_walk_proc_stay_in_their_container():
    import lib  # the support library of the rows

    assert lib.container_id("self") == lib.container_id(os.getpid())
    assert lib.in_my_container(os.getpid()) and lib.in_my_container(999999999) in (True, False)
    src = (ROOT / "qa" / "matrix" / "support" / "row.py").read_text()
    assert "in_my_container" in src[src.index("def procs") :]  # `procs()` filters by container


# ------------------------------------------------------------------ 3. the scrubber


def test_the_scrubber_matches_whole_words_only():
    s = qres.Scrubber("win", "bob_x")
    assert s("window and Windows and winter") == "window and Windows and winter"
    assert s("user win logged in") == "user <private> logged in"
    assert s("(win) win. win,") == "(<private>) <private>. <private>,"
    assert s("win_x win2 xwin") == "win_x win2 xwin" and s("bob_x!") == "<private>!"
    assert s("/home/win/work and /var/home/win/x") == "<home>/work and <home>/x"
    assert s("owner win@example.org") == "owner <email>"
    assert qres.Scrubber("alice")("Alice") == "Alice"  # case is part of the word


def test_the_lan_pattern_wants_four_octets():
    s = qres.Scrubber()
    for keep in ("version 10.2.1", "2.15.0", "192.168.1", "172.16.5 and 1.10.2.1.3", "10.2"):
        assert s(keep) == keep, keep
    for hide in ("10.2.1.5", "192.168.1.20", "172.31.0.9", "ip 10.0.0.1."):
        assert "<lan-address>" in s(hide), hide
    assert s("8.8.8.8") == "8.8.8.8"  # a public address is not a LAN address


# ------------------------------------------------------------------ 4. the exit code


def test_a_fail_is_never_hidden_by_a_blocked(tmp_path, monkeypatch):
    real_lock = guard.ContainerLock
    for stages, want in (
        ({"matrix": qres.FAIL, "stress": qres.BLOCKED}, 1),
        ({"stress": qres.BLOCKED}, rq.EXIT_REFUSED),
        ({}, 0),
    ):
        monkeypatch.setattr(rq, "CACHE", tmp_path / "cache")
        monkeypatch.setattr(rq, "ROOT", tmp_path / "repo")
        monkeypatch.setattr(guard, "ContainerLock", lambda c, rl=real_lock: rl(c, tmp_path))
        for name in rq.STAGE_FUNCS:
            st = stages.get(name, qres.PASS)
            monkeypatch.setitem(rq.STAGE_FUNCS, name, lambda ctx, st=st: rq.StageResult(st, "x"))
        monkeypatch.setattr(rq, "guarded", lambda ctx, name, fn: fn(ctx))
        monkeypatch.setattr(rq, "release_rpm", lambda ctx: (None, "no"))
        monkeypatch.setattr(rq, "stage_update", lambda ctx: rq.StageResult(qres.PASS, "ok"))
        box = rq.Box(
            "ai-agents",
            Scripted([("dlnet --version", 0, "dlnet 2.15.0")]),
            guard.Account("alice", 1000, "/home/alice"),
        )
        assert rq.main(["--work", str(tmp_path / "w"), "--restart"], box=box) == want, stages


# ------------------------------------------------------------------ 5. the agent login


def jwt(exp):
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{b({'alg': 'none'})}.{b({'exp': exp})}.sig"


def claude_login(home, minutes_left, now):
    d = home / ".claude"
    d.mkdir(parents=True, exist_ok=True)
    (d / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "ACCESS-SECRET",
                    "refreshToken": "REFRESH-SECRET",
                    "expiresAt": int((now + minutes_left * 60) * 1000),
                    "scopes": ["user:inference"],
                    "subscriptionType": "max",
                }
            }
        )
    )
    return d / ".credentials.json"


def test_the_claude_login_is_copied_without_its_refresh_token(tmp_path, capsys):
    now = time.time()
    real, scratch = tmp_path / "real", tmp_path / "scratch"
    src = claude_login(real, 600, now)
    before = src.read_text()
    ok, why = agent_creds.prepare("claude", real, scratch, need_seconds=1800, now=now)
    out = scratch / ".claude" / ".credentials.json"
    assert ok and out.is_file() and stat.S_IMODE(out.stat().st_mode) == 0o600
    body = json.loads(out.read_text())["claudeAiOauth"]
    assert (
        body["accessToken"] == "ACCESS-SECRET"
        and "refreshToken" not in body
        and body["subscriptionType"] == "max"
    )
    assert src.read_text() == before  # the owner's file is not touched
    assert "SECRET" not in why and "SECRET" not in capsys.readouterr().out
    agent_creds.remove("claude", scratch)
    assert not out.exists()
    agent_creds.remove("claude", scratch)  # twice is harmless


def test_a_login_that_expires_during_the_stage_is_not_used(tmp_path):
    now = time.time()
    real, scratch = tmp_path / "real", tmp_path / "scratch"
    claude_login(real, 10, now)  # 10 minutes left, the stage needs 30
    ok, why = agent_creds.prepare("claude", real, scratch, need_seconds=1800, now=now)
    assert not ok and "start `claude` once, then --resume" in why and "SECRET" not in why
    assert not (scratch / ".claude").exists()  # nothing was copied
    ok, why = agent_creds.prepare("claude", tmp_path / "nowhere", scratch, 60, now)
    assert not ok and "no login" in why
    (real / ".claude" / ".credentials.json").write_text("not json")
    ok, why = agent_creds.prepare("claude", real, scratch, 60, now)
    assert not ok and "cannot read" in why
    (real / ".claude" / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "x"}})
    )
    ok, why = agent_creds.prepare("claude", real, scratch, 60, now)
    assert not ok and "no expiry" in why


def test_the_codex_login_too(tmp_path):
    now = time.time()
    real, scratch = tmp_path / "real", tmp_path / "scratch"
    (real / ".codex").mkdir(parents=True)
    (real / ".codex" / "auth.json").write_text(
        json.dumps(
            {
                "OPENAI_API_KEY": None,
                "tokens": {
                    "access_token": jwt(now + 7200),
                    "refresh_token": "REFRESH-SECRET",
                    "id_token": "ID",
                    "account_id": "a",
                },
                "last_refresh": "x",
            }
        )
    )
    ok, _ = agent_creds.prepare("codex", real, scratch, 1800, now)
    body = json.loads((scratch / ".codex" / "auth.json").read_text())
    assert (
        ok
        and "refresh_token" not in body["tokens"]
        and body["tokens"]["access_token"].count(".") == 2
    )
    assert stat.S_IMODE((scratch / ".codex" / "auth.json").stat().st_mode) == 0o600
    agent_creds.remove("codex", scratch)
    assert not (scratch / ".codex" / "auth.json").exists()
    (real / ".codex" / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": jwt(now + 60), "refresh_token": "R"}})
    )
    assert not agent_creds.prepare("codex", real, scratch, 1800, now)[0]
    (real / ".codex" / "auth.json").write_text(json.dumps({"tokens": {"access_token": "no-jwt"}}))
    assert "no expiry" in agent_creds.prepare("codex", real, scratch, 60, now)[1]
    assert agent_creds.prepare("agy", real, scratch, 60, now) == (
        False,
        "agy has no login that can be copied safely",
    )


def test_the_login_is_removed_when_the_stage_fails(tmp_path):
    now = time.time()
    real, scratch = tmp_path / "real", tmp_path / "scratch"
    claude_login(real, 600, now)
    with (
        pytest.raises(RuntimeError),
        agent_creds.scoped("claude", real, scratch, 1800, now) as (ok, _),
    ):
        assert ok and (scratch / ".claude" / ".credentials.json").is_file()
        raise RuntimeError("the agent crashed")
    assert not (scratch / ".claude" / ".credentials.json").exists()


def test_the_agent_scenario_no_longer_copies_the_file_by_shell():
    s = rq.agent_scenario()
    assert (
        "cp " not in s["steps"] and ".credentials.json" not in s["steps"]
    )  # agent_exp.py does it, safely
    assert "agent_creds" in (ROOT / "qa/matrix/support/agent_exp.py").read_text()
    assert (
        ".credentials.json" in s["cleanup"] and "auth.json" in s["cleanup"]
    )  # and the runner removes it again
    assert guard.audit_script(s["steps"] + s["cleanup"]) == []


# ------------------------------------------------------------------ 6. noise


def snap_box(tmp_path, sequence):
    """A box whose snapshots are `sequence[i]` (text of the `find` output) one after the other."""
    it = iter(sequence)

    class B(Scripted):
        def __call__(self, cmd, timeout=600, inp=None):
            if "-printf" in cmd[-1]:
                self.scripts.append(cmd[-1])
                return 0, next(it)
            return super().__call__(cmd, timeout, inp)

    return rq.Box("ai-agents", B(), guard.Account("alice", 1000, "/home/alice"))


def snap(**files):
    return "#rpm 2.15.0-1\n" + "".join(f"{p}\tf\t1\t{m}\n" for p, m in files.items())


def test_paths_that_change_by_themselves_are_found_before_any_stage(monkeypatch):
    monkeypatch.setattr(rq.time, "sleep", lambda s: None)
    a = {".claude/projects/p/s.jsonl": "1.0", ".config/app/c": "5.0", ".dlnet/ui.json": "9.0"}
    b = {
        ".claude/projects/p/s.jsonl": "2.0",
        ".config/app/c": "5.0",
        ".dlnet/ui.json": "9.0",
        ".claude/history.jsonl": "3.0",
    }
    box = snap_box(None, [snap(**a), snap(**b)])
    noisy, protected = rq.find_noise(box, interval=30)
    assert (
        noisy == [".claude/history.jsonl", ".claude/projects/p"]
        or sorted(noisy) == sorted([".claude/projects/p", ".claude"])
        or ".claude/projects/p" in noisy
    )
    assert protected == []
    # ~/.dlnet, ~/.config/dlnet and the workspaces are never ignored this way
    c = dict(a, **{".dlnet/ui.json": "10.0", ".config/dlnet/x": "1", "dlnet-workspace/runs/a": "1"})
    box = snap_box(None, [snap(**a), snap(**c)])
    noisy, protected = rq.find_noise(box, interval=30)
    assert noisy == [] and sorted(protected) == [
        ".config/dlnet/x",
        ".dlnet/ui.json",
        "dlnet-workspace/runs/a",
    ]
    sleeps = []
    monkeypatch.setattr(rq, "NOISE_SECONDS", 30)
    monkeypatch.setattr(rq.time, "sleep", lambda s: sleeps.append(s))
    rq.find_noise(snap_box(None, [snap(**a), snap(**a)]))
    assert sleeps == [30]


def test_the_run_refuses_while_a_protected_path_moves(tmp_path, monkeypatch):
    monkeypatch.setattr(rq.time, "sleep", lambda s: None)
    box = snap_box(None, [snap(**{".dlnet/ui.json": "1"}), snap(**{".dlnet/ui.json": "2"})])
    ctx = rq.Ctx(args_of(), box, tmp_path, rq.State(tmp_path / "s.json"), rq.LEVELS["quick"])
    why = rq.check_noise(ctx)
    assert (
        why.startswith("refused:") and ".dlnet/ui.json" in why and "DLNet process of yours" in why
    )
    assert "noise" not in ctx.state.data["run"]


def test_noise_becomes_an_ignore_for_every_guard_and_is_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(rq.time, "sleep", lambda s: None)
    box = snap_box(None, [snap(**{".claude/h": "1"}), snap(**{".claude/h": "2"})])
    ctx = rq.Ctx(
        args_of(ignore=[".config/mine"]),
        box,
        tmp_path,
        rq.State(tmp_path / "s.json"),
        rq.LEVELS["quick"],
    )
    assert rq.check_noise(ctx) == ""  # before the update stage, so it covers every stage
    assert ctx.state.data["run"]["noise"] == [".claude"]  # the folder of the changing file
    assert ctx.ignore == [".config/mine", ".claude"]
    assert rq.check_noise(ctx) == ""  # a second call (resume) does not look again
    cmd = rq.matrix_cmd(ctx, tmp_path / "r.json")
    assert "--ignore" in cmd and ".claude" in cmd
    text = rq.render_summary(
        doc_of(),
        "quick",
        rq.LEVELS["quick"],
        noise=ctx.state.data["run"]["noise"],
        ignored=ctx.args.ignore,
    )
    assert "changes by itself" in text and "`.claude`" in text and "`.config/mine`" in text


def test_a_resumed_run_keeps_the_noise_it_found(tmp_path):
    ctx, _ = ctx_of(tmp_path)
    ctx.state.data["run"]["noise"] = [".claude"]
    assert ctx.ignore == [".claude"]


# ------------------------------------------------------------------ 7. the summary names what was not tested


def test_the_summary_groups_skipped_rows_by_reason():
    rows = [
        qres.Row(f"G-{i}", qres.SKIPPED, 0, "git is not in the installed environment", "matrix")
        for i in range(3)
    ]
    rows += [
        qres.Row("P-1", qres.SKIPPED, 0, "no CUDA device is visible", "gpu"),
        qres.Row("H-1", qres.NOT_RUN, 0, "human tier", "matrix"),
    ]
    text = rq.render_summary(doc_of(rows=rows), "full", rq.LEVELS["full"])
    assert "## Not tested" in text
    assert "git is not in the installed environment (3 rows): G-0, G-1, G-2" in text
    assert (
        "no CUDA device is visible (1 row): P-1" in text and "NOT RUN" in text and "human" in text
    )
    clean = rq.render_summary(doc_of(), "full", rq.LEVELS["full"])
    assert "Nothing was skipped" in clean
    many = [qres.Row(f"M-{i}", qres.SKIPPED, 0, "same reason", "matrix") for i in range(30)]
    shown = rq.render_summary(doc_of(rows=many), "full", rq.LEVELS["full"])
    assert "(30 rows): M-0" in shown and "M-29" not in shown and "and 22 more" in shown


# ------------------------------------------------------------------ the checklist knows the new commands


def test_the_checklist_has_rows_for_the_new_commands():
    keys = {r.key for r in cg.ROWS}
    assert {"novelty", "pack", "benchmark", "exp-check"} <= keys
    scs = cg.load_matrix()
    for key, sid in (
        ("novelty", "CLI-novelty"),
        ("pack", "CLI-pack"),
        ("benchmark", "CLI-benchmark"),
        ("exp-check", "CLI-exp"),
    ):
        row = next(r for r in cg.ROWS if r.key == key)
        assert sid in cg.cells(row, scs)[("cli", "works")]["ids"]
    assert cg.problems() == [] and len(cg.gaps()) <= cg.MAX_GAPS


# ------------------------------------------------------------------ the installed version may be older than the QA tools


class FakeInstalled:
    guarded = True

    def __init__(self, caps):
        self.caps = caps

    def exec(self, script, timeout):
        return 0, "CAPABILITIES " + json.dumps(self.caps) + "\n"


def test_what_the_installed_version_lacks_is_skipped_not_failed(tmp_path):
    caps = {"commands": ["design", "exp", "info"], "tools": ["dlnet_info"]}
    absent = rm.detect_absent(FakeInstalled(caps), "/tmp/dlnet-qa-x/support")
    assert (
        "cli:novelty" in absent
        and "ui:form:pack" in absent
        and "mcp:tool:dlnet_benchmark" in absent
    )
    assert "cli:design" not in absent and "mcp:tool:dlnet_info" not in absent
    inv = json.loads(rm.filtered_inventory(absent, tmp_path / "i.json").read_text())
    assert "cli:design" in inv and not any(k.startswith("cli:novelty") for k in inv)
    assert "mcp:tool:dlnet_novelty" not in inv
    out = rm.run_scenario(
        make_sc(id="CLI-novelty", group="CLI", covers=["cli:novelty"]),
        FakeInstalled(caps),
        {"absent": absent, "pkgs": {}},
        {},
        tmp_path,
    )
    assert out.status == "SKIPPED" and "not in the installed version" in out.reason
    assert (
        rm.detect_absent(type("T", (), {"exec": lambda s, c, t: (1, "")})(), "/x") == set()
    )  # unknown: nothing skipped


# ------------------------------------------------------------------ the login folders of the login shell


def test_the_login_is_read_from_the_folder_the_login_shell_names(tmp_path):
    """On the owner's Toolbx CLAUDE_CONFIG_DIR / CODEX_HOME name folders outside HOME."""
    now = time.time()
    real_home, scratch = tmp_path / "home", tmp_path / "scratch"
    outside = tmp_path / "elsewhere" / "claude-cfg"
    claude_login(outside.parent, 600, now)  # makes elsewhere/.claude/.credentials.json
    (outside.parent / ".claude").rename(outside)
    before = (outside / ".credentials.json").read_text()
    ok, why = agent_creds.prepare("claude", real_home, scratch, 1800, now, source=outside)
    assert ok, why
    out = scratch / ".claude" / ".credentials.json"  # the scratch layout does not change
    assert out.is_file() and "refreshToken" not in out.read_text()
    assert (outside / ".credentials.json").read_text() == before  # only read
    assert (
        agent_creds.prepare("claude", real_home, scratch, 1800, now)[0] is False
    )  # the default folder has none
    codex = tmp_path / "elsewhere" / "codex-home"
    codex.mkdir()
    (codex / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": jwt(now + 7200), "refresh_token": "R"}})
    )
    assert agent_creds.prepare("codex", real_home, scratch, 1800, now, source=codex)[0]


class Login:
    def __init__(self, out):
        self.out, self.scripts = out, []

    def exec(self, script, timeout):
        self.scripts.append(script)
        return 0, self.out


def test_the_runner_hands_the_login_folders_to_the_rows_under_its_own_names():
    t = Login("/mnt/cfg/claude\n/mnt/cfg/codex")
    assert rm.login_dirs(t) == {
        "QA_CLAUDE_DIR": "/mnt/cfg/claude",
        "QA_CODEX_DIR": "/mnt/cfg/codex",
    }
    assert "CLAUDE_CONFIG_DIR" in t.scripts[0] and "CODEX_HOME" in t.scripts[0]
    assert rm.login_dirs(Login("\n")) == {}  # not set: the rows use HOME/.claude and HOME/.codex
    assert rm.login_dirs(Login("/a\n")) == {"QA_CLAUDE_DIR": "/a"}
    assert "QA_CLAUDE_DIR" not in guard.SHELL_GUARDS  # the guard drops CLAUDE*, our own names stay
    pre = rm.prelude(
        rm.InstalledTarget("c", "r"),
        "/tmp/dlnet-qa-x",
        "/home/a",
        {"QA_CLAUDE_DIR": "/mnt/cfg/claude"},
    )
    assert "QA_CLAUDE_DIR=/mnt/cfg/claude" in pre and pre.index("QA_CLAUDE_DIR") < pre.index(
        "QA GUARD"
    )


def test_agent_exp_reads_the_login_from_the_handed_over_folders():
    src = (ROOT / "qa/matrix/support/agent_exp.py").read_text()
    assert "QA_CLAUDE_DIR" in src and "QA_CODEX_DIR" in src and "source=" in src


# ------------------------------------------------------------------ research journeys and BUG-056 on the installed product


def test_the_pack_journeys_and_the_config_dir_row_are_scenarios():
    ids = {
        s["id"]: s for s in json.loads((ROOT / "qa/matrix/matrix.json").read_text())["scenarios"]
    }
    for sid in ("J12-research-pack", "J13-pack-one-byte", "CLIENT-claude-config-dir"):
        assert sid in ids and ids[sid]["tier"] == "automated", sid
    assert {"cli:novelty", "cli:benchmark", "cli:pack"} <= set(ids["J12-research-pack"]["covers"])
    assert "BUG-056" in ids["CLIENT-claude-config-dir"]["title"]


def test_a_journey_that_uses_a_command_the_installed_version_lacks_is_skipped(tmp_path):
    caps = {"commands": ["design", "info"], "tools": ["dlnet_info"]}
    absent = rm.detect_absent(FakeInstalled(caps), "/tmp/dlnet-qa-x/support")
    sc = make_sc(
        id="J12-research-pack", group="J", covers=["cli:design", "cli:novelty", "cli:pack"]
    )
    out = rm.run_scenario(sc, FakeInstalled(caps), {"absent": absent, "pkgs": {}}, {}, tmp_path)
    assert (
        out.status == "SKIPPED"
        and "novelty" in out.reason
        and "pack" in out.reason
        and "design" not in out.reason
    )


def test_the_config_dir_row_checks_the_file_the_client_reads(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "qa/matrix/support"))
    import client_probe

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    calls = []

    def fake_sh(argv, env=None, timeout=300, cwd=None, inp=None):
        calls.append((argv, env))
        cfg = Path(env["CLAUDE_CONFIG_DIR"])
        if argv[1:4] == ["mcp", "register", "claude"]:
            target = home / ".claude.json" if WRONG[0] else cfg / ".claude.json"
            target.write_text('{"mcpServers": {"dlnet": {"args": ["mcp", "--stdio"]}}}')
            return 0, "registered claude"
        if argv[1:3] == ["mcp", "list"]:
            return 0, json.dumps(
                [{"client": "claude", "registered": True, "file": str(cfg / ".claude.json")}]
            )
        if argv[1:3] == ["mcp", "unregister"]:
            (cfg / ".claude.json").write_text("{}")
            return 0, "removed"
        return 0, ""

    monkeypatch.setattr(client_probe.lib, "sh", fake_sh)
    monkeypatch.setattr(
        client_probe.shutil if hasattr(client_probe, "shutil") else __import__("shutil"),
        "which",
        lambda n: None,
    )
    WRONG = [False]
    assert client_probe.config_dir() == 0
    assert all(e["CLAUDE_CONFIG_DIR"] == str(tmp_path / "claude-cfg") for _, e in calls)
    WRONG[0] = True  # the old bug: the file the client does not read
    assert client_probe.config_dir() == 1


def test_the_one_byte_journey_changes_exactly_one_byte_of_a_file_of_the_pack(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "qa/matrix/support"))
    import research_pack

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    pack = tmp_path / "j13" / "packs" / "bm1" / "packages" / "original"
    pack.mkdir(parents=True)
    (pack / "blocks.py").write_text("def body():\n    return 1\n")
    original = (pack / "blocks.py").read_bytes()
    verdicts = []

    def fake_sh(argv, env=None, timeout=300, cwd=None, inp=None):
        if argv[1:3] == ["pack", "verify"]:
            target = Path(argv[3])
            changed = (target / "packages/original/blocks.py").read_bytes() != original
            verdicts.append(changed)
            return (
                (1, "FAIL  packages/original/blocks.py: hash differs")
                if changed
                else (0, "all PASS")
            )
        return 0, ""

    monkeypatch.setattr(research_pack, "prepare", lambda rep, w: tmp_path / "z.zip")
    monkeypatch.setattr(research_pack.lib, "sh", fake_sh)
    assert research_pack.j13() == 0
    forged = (tmp_path / "j13" / "packs" / "forged" / "packages/original/blocks.py").read_bytes()
    assert len(forged) == len(original) and sum(a != b for a, b in zip(forged, original)) == 1
    assert verdicts == [True, False]  # the forged copy fails, the untouched pack passes
    monkeypatch.setattr(research_pack.lib, "sh", lambda *a, **k: (0, "all PASS"))
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(tmp_path / "j13" / "packs" / "forged")
    assert research_pack.j13() == 1  # a forged pack that verifies is a BAD
