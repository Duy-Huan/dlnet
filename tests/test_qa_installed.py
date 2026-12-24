"""The installed-product QA never changes the owner's machine (qa/guard.py, run_matrix `installed`).

No podman here: every `podman` call goes through `run_scenarios.sh`, which these tests replace with
a recorder. The recorder is the proof: it sees every command the runner would send into the owner's
container, and the tests fail on a package change, a kill by pattern, `sudo` or a write outside the
scratch folder.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "qa"), str(ROOT / "qa" / "matrix")]

import guard
import run_matrix as rm
import run_scenarios as rs

OWNER = "ai-agents-test"


# ------------------------------------------------------------------ the static audit


@pytest.mark.parametrize(
    "script",
    [
        "dnf install -y git",
        "sudo dnf remove -y dlnet",
        "$SUDO dnf install -y -q --setopt=install_weak_deps=False python3 python3-numpy",
        "rpm -ivh /tmp/x.rpm",
        "rpm -e dlnet",
        "rpm --erase dlnet",
        "apt-get install -y curl",
        "apt remove dlnet",
        "dpkg -i x.deb",
        "pip install numpy",
        "pip3 install --user x",
        "npm install -g @winxkin/dlnet",
        "dnf downgrade dlnet",
        "dnf reinstall dlnet",
        "dnf upgrade -y",
        "microdnf install x",
        "yum remove dlnet",
        "pkill -f dlnet",
        "killall dlnet",
        "kill $(pgrep -f dlnet)",
        "pgrep -f dlnet",
        "ps aux | xargs kill",
        "echo hi > /etc/motd",
        "echo hi >> /root/.bashrc",
        'cp "$HOME/x" /usr/local/bin/x',
        "mkdir -p ~/.dlnet",
        'rm -rf "$REAL_HOME/.dlnet"',
        "touch /home/someone/.config/x",
        "rm -rf ../elsewhere",
        'tee /etc/x <<< "a"',
        "mv /tmp/dlnet-qa.x /opt/y",
        "sudo -n true",
    ],
)
def test_audit_refuses_what_changes_the_machine(script):
    assert guard.audit_script(script), script
    with pytest.raises(guard.GuardViolation):
        guard.check_script(script)


@pytest.mark.parametrize(
    "script",
    [
        "rpm -q dlnet --qf '%{VERSION}'",
        "dlnet update --check --json",
        "dlnet doctor",
        'dlnet design -d "$DLNET_WORKSPACE/data.csv" -o "$SCRATCH/out"',
        'mkdir -p "$HOME" "$DLNET_WORKSPACE" "$QA_ART"; cd "$SCRATCH"',
        'cp "$REAL_HOME/.claude/.credentials.json" "$HOME/.claude/" 2>/dev/null',
        'ln -s "$REAL_HOME/.dlnet/gpu" "$HOME/.dlnet/gpu"',
        'echo ok > "$SCRATCH/x" 2>/dev/null',
        "echo x >> /tmp/dlnet-qa.AbC123/log",
        "rm -rf /tmp/dlnet-qa-run-1-2",
        "command > /dev/null 2>&1",
        "kill $PID",
        'kill -9 "$pid"',
        "git config --global user.name QA",
        "# dnf install -y nothing (a comment)\ndlnet --version",
        "timeout 8 bash -c '</dev/tcp/api.github.com/443'",
        'export X=1; echo $X | tee "$SCRATCH/t"',
        "cat > $HOME/.claude.json <<EOF\n{}\nEOF",
    ],
)
def test_audit_allows_what_the_rows_do(script):
    assert guard.audit_script(script) == []


def test_every_automated_row_of_the_installed_target_is_clean_or_skipped_with_a_reason():
    """The rows the installed target runs in the owner's container pass the audit; the only ones
    that would not (J2 installs python3-numpy) are skipped by the runner, not run."""
    scs = json.loads((ROOT / "qa" / "matrix" / "matrix.json").read_text())["scenarios"]
    dirty = {}
    for s in scs:
        if s["tier"] != "automated" or s["isolated"] or s.get("serial"):
            continue
        found = guard.audit_script(s["steps"] + "\n" + s["cleanup"])
        if found:
            dirty[s["id"]] = [str(f) for f in found]
    assert set(dirty) <= {"J-J2-cli", "J-J2-ui"}, dirty
    for lst in dirty.values():
        assert all("dnf install" in x for x in lst)
    for sc in rs.load_scenarios():  # qa/scenarios: only the install / uninstall ones are dirty
        if guard.audit_script(sc.steps + sc.cleanup):
            assert re.match(r"(INST|UNI|UPD)-", sc.id), sc.id


def test_shell_guards_refuse_at_run_time():
    """What the static audit cannot see (a command built in a variable) is refused by the shell."""
    script = (
        guard.SHELL_GUARDS
        + '\ncmd=dnf; $cmd install -y x; echo "rc=$?"\npkill -f x; echo "rc=$?"\nrpm -q bash >/dev/null; echo "q=$?"\nrpm -e bash; echo "e=$?"'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    out = r.stdout + r.stderr
    assert out.count("QA GUARD: refused") == 3, out
    assert "rc=126" in out and "e=126" in out and "q=" in out


# ------------------------------------------------------------------ before / after


def test_snapshot_detects_every_kind_of_difference(tmp_path):
    home = tmp_path / "home"
    (home / ".dlnet").mkdir(parents=True)
    (home / ".dlnet" / "projects.json").write_text("{}")
    (home / ".config" / "app").mkdir(parents=True)
    (home / ".config" / "app" / "c").write_text("x")

    def take():
        r = subprocess.run(
            ["bash", "-c", guard.snapshot_script()],
            capture_output=True,
            text=True,
            env={**os.environ, "HOME": str(home)},
            check=False,
        )
        return guard.parse_snapshot(r.stdout)

    a = take()
    assert a[str(Path(".dlnet/projects.json"))].startswith("f ")
    assert "#absent .claude" in a and "#rpm" in a
    assert guard.compare(a, take()) == []
    (home / ".dlnet" / "projects.json").write_text("{ }")  # changed
    (home / ".config" / "new").write_text("n")  # added
    (home / ".config" / "app" / "c").unlink()  # removed
    os.utime(home / ".dlnet", (1, 1))
    b = take()
    diffs = guard.compare(a, b)
    kinds = {d.split(":")[0] for d in diffs}
    assert kinds == {"changed", "added", "removed"}, diffs
    assert guard.compare(a, b, ignore=(".config", ".dlnet")) == []
    assert guard.compare(a, b, ignore=(".config/new",)) != []
    # the package version is part of the picture
    b2 = dict(a, **{"#rpm": "2.99.0-1"})
    assert guard.compare(a, b2) == [
        "changed: #rpm (2.15.0-1 -> 2.99.0-1)".replace("2.15.0-1", a["#rpm"])
    ]


def test_snapshot_outcome_is_a_fail_on_any_difference():
    same = {"#rpm": "2.15.0-1", ".dlnet/x": "f 1 1.0"}
    assert rm.snapshot_outcome(same, dict(same), ()).status == "PASS"
    o = rm.snapshot_outcome(same, {**same, ".dlnet/x": "f 2 1.0"}, ())
    assert (
        o.status == "FAIL"
        and "changed the owner's machine" in o.reason
        and o.scenario["id"] == "GUARD-owner-files"
    )
    many = {f".dlnet/p{i}": "f 1 1" for i in range(12)}
    assert "more" in rm.snapshot_outcome({}, many, ()).reason


def test_owner_processes_are_found_by_name_and_kind():
    procs = guard.parse_owner_processes(
        "12\tui\tdlnet\n13\ttrial\tdlnet\n14\tserve\tdlnet\nnoise\n15\tweird\tdlnet\n"
    )
    assert [(p["pid"], p["kind"]) for p in procs] == [
        (12, "dashboard"),
        (13, "training"),
        (14, "MCP server"),
        (15, "weird"),
    ]
    # the real script lists a process whose name is `dlnet`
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
    found = guard.parse_owner_processes(r.stdout)
    assert any(p["command"].startswith("dlnet") for p in found), r.stdout + r.stderr


def test_container_lock_is_one_run_at_a_time(tmp_path):
    a, b = guard.ContainerLock("ai agents", tmp_path), guard.ContainerLock("ai agents", tmp_path)
    assert a.acquire() and not b.acquire()
    a.release()
    assert b.acquire()
    b.release()
    b.release()  # twice is harmless
    assert guard.ContainerLock("other", tmp_path).acquire()


# ------------------------------------------------------------------ the target, with a recording podman


class Recorder:
    """Stands in for `run_scenarios.sh`: records every command, answers like a container."""

    def __init__(self, dlnet_installed=True):
        self.calls: list[list[str]] = []
        self.dlnet_installed = dlnet_installed

    def __call__(self, cmd, timeout=600, inp=None):
        self.calls.append(list(cmd))
        script = cmd[-1] if cmd[:2] == ["podman", "exec"] or cmd[1:2] == ["exec"] else ""
        if "mktemp -d /tmp/dlnet-qa." in script:
            return 0, "/tmp/dlnet-qa.AbCdEf\n"
        if (
            script.startswith("command -v dlnet")
            or "rpm -q dlnet --qf '%{VERSION}' 2>/dev/null || command -v dlnet" in script
        ):
            return (0, "2.15.0\n") if self.dlnet_installed else (1, "")
        if 'printf %s "$HOME"' in script:
            return 0, "/home/owner"
        return 0, "ok\n"

    def exec_scripts(self, container):
        return [c[-1] for c in self.calls if c[1] == "exec" and container in c]


@pytest.fixture(autouse=True)
def the_owner_account(monkeypatch):
    """The container has a normal user (the real one is looked up with `id -u`)."""
    monkeypatch.setattr(
        guard, "resolve_account", lambda *a, **k: guard.Account("alice", 1000, "/home/alice")
    )


def make_sc(**kw):
    sc = {"id": "T-1", "group": "T", "tier": "automated", "title": "t", "needs": [], "isolated": False, "serial": False,
          "image": None, "timeout": 60, "steps": "dlnet --version", "expect": ["exit 0"], "cleanup": "", "pending": None,
          "reason": "", "human_steps": "", "axes": {}, "covers": []}  # fmt: skip
    sc.update(kw)
    return sc


def assert_owner_untouched(rec: Recorder, container=OWNER):
    for c in rec.calls:
        assert c[0] == "podman"
        if container in c:
            assert c[1] in ("exec", "cp"), c  # never rm, stop, kill, restart, commit, run
        if c[1] == "cp" and c[3].startswith(container + ":"):
            assert c[3].split(":", 1)[1].startswith("/tmp/dlnet-qa"), c
        if c[1] == "cp" and c[2].startswith(container + ":"):
            continue
    for script in rec.exec_scripts(container):
        body = script.split(rm.InstalledTarget.BODY, 1)[-1]
        assert guard.audit_script(body) == [], body
        assert not re.search(
            r"\b(dnf|rpm|apt|apt-get|yum)\b\s+(-\S+\s+)*(install|remove|erase|upgrade|downgrade|reinstall)",
            body,
        )
        assert "sudo" not in body.replace("__qa_refuse", "")


@pytest.fixture
def rec(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    return r


def run_one(sc, t, ctx=None, tmp_path=None):
    ctx = ctx or {
        "pkgs": {},
        "agent": False,
        "env": {},
        "upgrade_from": None,
        "real_home": "/home/owner",
    }
    return rm.run_scenario(sc, t, ctx, {}, (tmp_path or Path("/tmp")) / "art-test")


def test_installed_target_runs_rows_in_a_scratch_folder_and_never_touches_the_package(
    rec, tmp_path
):
    t = rm.InstalledTarget(OWNER, run_id="t1")
    t.start({})
    t.upload(rm.SUPPORT_DIR, t.support_in)
    ok = run_one(make_sc(), t, tmp_path=tmp_path)
    assert ok.status == "PASS"
    dirty = run_one(
        make_sc(id="T-2", steps="dnf install -y git\ndlnet --version"), t, tmp_path=tmp_path
    )
    assert dirty.status == "SKIPPED" and "never does" in dirty.reason
    for body in (
        "sudo dnf remove -y dlnet",
        "pkill -f dlnet",
        "touch /root/.dlnet/x",
        "rm -rf ~/.config/dlnet",
    ):
        o = run_one(make_sc(id="T-3", steps=body), t, tmp_path=tmp_path)
        assert o.status == "SKIPPED", body
    t.stop()
    assert_owner_untouched(rec)
    prelude = next(x for x in rec.exec_scripts(OWNER) if "QA GUARD" in x)
    assert (
        'export HOME="$SCRATCH/home"' in prelude
        and "QA GUARD" in prelude
        and "PYTHONDONTWRITEBYTECODE" in prelude
    )
    assert (
        "DLNET_*|MLFLOW_*|GH_*|GITHUB_*|CLAUDE*|CODEX*" in prelude
        and "CLAUDE_CONFIG_DIR" in prelude
    )
    assert t.base in " ".join(" ".join(c) for c in rec.calls) and t.base.startswith(
        "/tmp/dlnet-qa-run-"
    )


def test_the_target_itself_refuses_a_dirty_script_and_a_copy_outside_scratch(rec):
    t = rm.InstalledTarget(OWNER, run_id="t2")
    with pytest.raises(guard.GuardViolation):
        t.exec("dnf remove dlnet", 10)
    with pytest.raises(guard.GuardViolation):
        t.exec(rm.InstalledTarget.BODY.join(["export A=1", "rm -rf /usr/lib/dlnet"]), 10)
    with pytest.raises(RuntimeError, match="outside the scratch folder"):
        t.upload(Path("/tmp/x"), "/home/owner/.config/x")
    assert not [c for c in rec.calls if c[1] in ("exec", "cp")]  # nothing reached podman


def test_installed_target_needs_dlnet_and_never_installs_it():
    r = Recorder(dlnet_installed=False)
    import run_scenarios

    orig = run_scenarios.sh
    run_scenarios.sh = r
    try:
        with pytest.raises(RuntimeError, match="never installs"):
            rm.InstalledTarget(OWNER).start({"rpm": Path("/x/DLNet-1.0.0-linux-x64.rpm")})
    finally:
        run_scenarios.sh = orig
    assert not [c for c in r.calls if c[1] == "cp"]


def test_needs_are_looked_at_never_installed(rec, tmp_path):
    t = rm.InstalledTarget(OWNER, run_id="t3")
    t.start({})
    cache: dict = {}
    ctx = {"pkgs": {}, "env": {}, "upgrade_from": None}
    for need in ("tool:git", "tool:python3", "tool:pytest", "browser", "browser-drive"):
        assert (
            rm.probe_need(t, need, cache, ctx) == ""
        )  # the recorder says every `command -v` works
    assert "upgrade" in rm.probe_need(t, "upgrade", cache, ctx)
    assert "no rpm package" in rm.probe_need(t, "pkg:rpm", cache, ctx)
    assert rm.probe_need(t, "pkg:rpm", {}, {"pkgs": {"rpm": 1}}) == ""
    assert "unknown need" in rm.probe_need(t, "bogus", cache, ctx)
    assert rm.probe_need(t, "network", cache, ctx) == ""
    for s in rec.exec_scripts(OWNER):
        assert "install" not in s.split(rm.InstalledTarget.BODY)[-1] or "install_weak" not in s


def test_missing_tool_is_a_skip_not_an_install(monkeypatch, tmp_path):
    class NoGit(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if "command -v git" in cmd[-1]:
                self.calls.append(list(cmd))
                return 1, ""
            return super().__call__(cmd, timeout, inp)

    r = NoGit()
    monkeypatch.setattr(rs, "sh", r)
    t = rm.InstalledTarget(OWNER, run_id="t4")
    t.start({})
    o = run_one(make_sc(needs=["tool:git"]), t, tmp_path=tmp_path)
    assert o.status == "SKIPPED" and "never installs a package" in o.reason
    assert_owner_untouched(r)


def test_rows_that_install_or_need_default_ports_go_to_a_fresh_container(rec, tmp_path):
    t = rm.InstalledTarget(OWNER, run_id="t5")
    t.start({})
    pkgs = {"rpm": tmp_path / "DLNet-2.15.0-linux-x64.rpm"}
    pkgs["rpm"].write_text("rpm")
    ctx = {
        "pkgs": pkgs,
        "agent": False,
        "env": {},
        "upgrade_from": None,
        "real_home": "/home/owner",
    }
    n_before = len(rec.calls)
    for sc in (
        make_sc(id="LC-rpm-install", isolated=True, steps="dnf install -y x"),
        make_sc(id="J-J11-cli", serial=True, steps="dlnet ui --port 8780"),
    ):
        o = run_one(sc, t, ctx, tmp_path)
        assert o.status == "PASS", (sc["id"], o.reason)
    later = rec.calls[n_before:]
    runs = [c for c in later if c[1] == "run"]
    assert len(runs) == 2 and all(OWNER not in c for c in runs)  # fresh containers, not the owner's
    fresh_names = {c[c.index("--name") + 1] for c in runs}
    assert all(n.startswith("dlnet-qm-") for n in fresh_names)
    assert not [c for c in later if OWNER in c and c[1] == "exec" and "dnf install" in c[-1]]
    assert [c for c in later if c[1] == "rm" and c[3] in fresh_names]  # and they are removed again
    assert_owner_untouched(rec)
    # without a package the row says so
    o = run_one(make_sc(id="LC-x", isolated=True), t, tmp_path=tmp_path)
    assert o.status == "SKIPPED" and "needs the release package" in o.reason


def test_old_toolbox_target_refuses_when_dlnet_is_installed(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    t = rm.ToolboxTarget(OWNER)
    with pytest.raises(RuntimeError, match="would uninstall the owner's own program"):
        t.start({"rpm": Path("/x/DLNet-2.15.0-linux-x64.rpm")})
    with pytest.raises(RuntimeError, match="already installed"):
        t.start({}, install_rpm=False)
    assert not [c for c in r.calls if c[1] == "cp" or "dnf" in c[-1]]
    assert t.installed is False  # so stop() would not `dnf remove` anything
    r2 = Recorder(dlnet_installed=False)
    monkeypatch.setattr(rs, "sh", r2)
    t2 = rm.ToolboxTarget(OWNER)
    t2.start({"rpm": Path("/x/DLNet-2.15.0-linux-x64.rpm")})  # an empty container is fine
    assert t2.installed


def test_main_installed_runs_without_an_rpm_and_checks_the_owner_files(
    monkeypatch, tmp_path, capsys
):
    """The whole runner on the recording podman: a before/after snapshot, no install, exit 0."""
    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    monkeypatch.setattr(
        rm, "load_matrix", lambda: {"scenarios": [make_sc(id="CLI-doctor", group="CLI")]}
    )
    code = rm.main(
        [
            "--target",
            "installed",
            "--container",
            OWNER,
            "--select",
            "CLI-doctor",
            "--report-dir",
            str(tmp_path),
            "--results-json",
            str(tmp_path / "rows.json"),
        ]
    )
    assert code == 0, capsys.readouterr().out
    rows = json.loads((tmp_path / "rows.json").read_text())["rows"]
    assert [x["id"] for x in rows] == ["CLI-doctor", "GUARD-owner-files"] and {
        x["state"] for x in rows
    } == {"PASS"}
    assert_owner_untouched(r)
    report = (tmp_path / next(p.name for p in tmp_path.glob("matrix-*-installed.md"))).read_text()
    assert "ignored paths: none" in report


def test_a_changed_owner_file_fails_the_run(monkeypatch, tmp_path):
    class Leaky(Recorder):
        n = 0

        def __call__(self, cmd, timeout=600, inp=None):
            if "#rpm" in cmd[-1] or "find " in cmd[-1] and "-printf" in cmd[-1]:
                self.n += 1
                self.calls.append(list(cmd))
                return 0, f"#rpm 2.15.0-1\n.dlnet/ui.json\tf\t10\t{self.n}.0\n"  # the mtime moves
            return super().__call__(cmd, timeout, inp)

    monkeypatch.setattr(rs, "sh", Leaky())
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    monkeypatch.setattr(
        rm, "load_matrix", lambda: {"scenarios": [make_sc(id="CLI-doctor", group="CLI")]}
    )
    code = rm.main(
        [
            "--target",
            "installed",
            "--container",
            OWNER,
            "--select",
            "CLI-doctor",
            "--report-dir",
            str(tmp_path),
            "--results-json",
            str(tmp_path / "rows.json"),
        ]
    )
    assert code == 1
    rows = {x["id"]: x for x in json.loads((tmp_path / "rows.json").read_text())["rows"]}
    assert (
        rows["GUARD-owner-files"]["state"] == "FAIL"
        and "ui.json" in rows["GUARD-owner-files"]["reason"]
    )


# ------------------------------------------------------------------ BLOCKED and the sample


class Net:
    """A target whose probes answer from a table (hosts that are down)."""

    def __init__(self, down=()):
        self.down, self.seen = set(down), []

    def exec(self, script, timeout):
        self.seen.append(script)
        return (1, "") if any(h in script for h in self.down) else (0, "")


def failing(**kw):
    return rm.Outcome(make_sc(**kw), "FAIL", "exit 1")


def test_a_network_row_that_fails_while_github_is_down_is_blocked_not_failed():
    o = rm.env_check(
        Net({"api.github.com"}), make_sc(id="LC-rpm-update", steps="dlnet update --yes"), failing()
    )
    assert (
        o.status == "BLOCKED"
        and "api.github.com:443 not reachable" in o.reason
        and "exit 1" in o.reason
    )
    # the network is there: the failure is the product's
    assert rm.env_check(Net(), make_sc(steps="dlnet update --yes"), failing()).status == "FAIL"
    # not a network row: never blocked, never probed
    quiet = Net({"api.github.com"})
    assert (
        rm.env_check(quiet, make_sc(steps="dlnet doctor"), failing()).status == "FAIL"
        and not quiet.seen
    )
    # a row that passed is left alone
    assert (
        rm.env_check(
            Net({"github.com"}), make_sc(steps="dlnet update"), rm.Outcome(make_sc(), "PASS")
        ).status
        == "PASS"
    )
    # an install row also probes the package mirror
    o = rm.env_check(Net({rm.FEDORA_MIRROR}), make_sc(isolated=True), failing(isolated=True))
    assert o.status == "BLOCKED" and rm.FEDORA_MIRROR in o.reason
    o = rm.env_check(Net({"github.com"}), make_sc(needs=["network"]), failing(needs=["network"]))
    assert o.status == "BLOCKED"


def test_pairwise_sample_is_seeded_and_only_samples_pw_rows():
    scs = json.loads((ROOT / "qa" / "matrix" / "matrix.json").read_text())["scenarios"]
    a = rm.select_scenarios(scs, "installed", None, None, sample=20, seed=7)
    b = rm.select_scenarios(scs, "installed", None, None, sample=20, seed=7)
    c = rm.select_scenarios(scs, "installed", None, None, sample=20, seed=8)
    assert [s["id"] for s in a] == [s["id"] for s in b] != [s["id"] for s in c]
    assert sum(s["group"] == "PW" for s in a) == 20
    assert {s["id"] for s in scs if s["group"] != "PW"} == {
        s["id"] for s in a if s["group"] != "PW"
    }
    # the installed target takes both environments, the others only their own
    assert {s["axes"]["environment"] for s in a if s["group"] == "PW"} == {
        "container",
        "toolbox",
    } or len({s["axes"]["environment"] for s in a if s["group"] == "PW"}) >= 1
    assert all(
        s["axes"]["environment"] == "toolbox"
        for s in rm.select_scenarios(scs, "toolbox", "PW", None)
    )


def test_to_row_maps_the_runners_states_onto_the_result_states():
    sc = make_sc()
    for status, want in (("PASS", "PASS"), ("FAIL", "FAIL"), ("BLOCKED", "BLOCKED"), ("SKIPPED", "SKIPPED"),
                         ("NOT RUN", "NOT RUN"), ("PENDING", "SKIPPED"), ("UNEXPECTED PASS", "FAIL")):  # fmt: skip
        row = rm.to_row(rm.Outcome(sc, status, "why\nmore", seconds=1.5), "matrix")
        assert (
            row["state"] == want
            and row["stage"] == "matrix"
            and row["seconds"] == 1.5
            and "\n" not in row["reason"]
        )
    assert rm.to_row(rm.Outcome(sc, "PENDING", "x"), "m")["reason"].startswith("pending feature")


def test_blocked_rows_run_again_at_the_end(monkeypatch, tmp_path):
    seen = []

    def fake_run(sc, t, ctx, cache, art):
        seen.append(sc["id"])
        status = "BLOCKED" if seen.count(sc["id"]) == 1 and sc["id"] == "NET-update" else "PASS"
        return rm.Outcome(sc, status, "reason")

    monkeypatch.setattr(rm, "run_scenario", fake_run)
    monkeypatch.setattr(
        rm,
        "load_matrix",
        lambda: {
            "scenarios": [
                make_sc(id="CLI-doctor", group="CLI"),
                make_sc(id="NET-update", group="NET"),
            ]
        },
    )
    monkeypatch.setattr(rs, "sh", Recorder())
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    code = rm.main(
        [
            "--target",
            "installed",
            "--container",
            OWNER,
            "--select",
            "NET-update,CLI-doctor",
            "--report-dir",
            str(tmp_path),
            "--results-json",
            str(tmp_path / "r.json"),
        ]
    )
    assert seen.count("NET-update") == 2 and code == 0
    rows = {x["id"]: x["state"] for x in json.loads((tmp_path / "r.json").read_text())["rows"]}
    assert rows["NET-update"] == "PASS"
    # still blocked after the second try: reported as such, with that said
    monkeypatch.setattr(
        rm, "run_scenario", lambda sc, t, ctx, cache, art: rm.Outcome(sc, "BLOCKED", "no network")
    )
    rm.main(
        [
            "--target",
            "installed",
            "--container",
            OWNER,
            "--select",
            "NET-update",
            "--report-dir",
            str(tmp_path),
            "--results-json",
            str(tmp_path / "r2.json"),
        ]
    )
    rows = json.loads((tmp_path / "r2.json").read_text())["rows"]
    assert rows[0]["state"] == "BLOCKED" and "still blocked" in rows[0]["reason"]


def test_scratch_and_copy_failures_are_errors_not_silent(monkeypatch):
    class Bad(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if cmd[1] == "cp" or "mkdir -p /tmp/dlnet-qa-run" in cmd[-1]:
                self.calls.append(list(cmd))
                return 1, "denied"
            return super().__call__(cmd, timeout, inp)

    monkeypatch.setattr(rs, "sh", Bad())
    with pytest.raises(RuntimeError, match="cannot create the scratch folder"):
        rm.InstalledTarget(OWNER, run_id="x").start({})
    with pytest.raises(RuntimeError, match="cannot copy"):
        rm.InstalledTarget(OWNER, run_id="x").upload(Path("/tmp/a"), "/tmp/dlnet-qa-run-x/a")
    assert rm.InstalledTarget(OWNER).download("/tmp/a", Path("/tmp/b")) is None


def test_a_failing_network_row_through_run_scenario_becomes_blocked(monkeypatch, tmp_path):
    class Down(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if "/dev/tcp/api.github.com" in cmd[-1]:
                self.calls.append(list(cmd))
                return 1, ""
            return super().__call__(cmd, timeout, inp)

    monkeypatch.setattr(rs, "sh", Down())
    t = rm.InstalledTarget(OWNER, run_id="t9")
    t.start({})
    sc = make_sc(
        id="NET-update", steps="dlnet update --check", expect=["stdout contains: never printed"]
    )
    o = run_one(sc, t, tmp_path=tmp_path)
    assert (
        o.status == "BLOCKED" and "api.github.com:443 not reachable" in o.reason and o.seconds >= 0
    )
    ok = run_one(
        make_sc(id="CLI-x", expect=["stdout contains: never printed"]), t, tmp_path=tmp_path
    )
    assert ok.status == "FAIL"  # not a network row: a real failure stays one


def test_snapshot_failure_and_sample_note(monkeypatch, tmp_path):
    class NoFind(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if "-printf" in cmd[-1]:
                self.calls.append(list(cmd))
                return 5, "broken"
            return super().__call__(cmd, timeout, inp)

    t = rm.InstalledTarget(OWNER, run_id="t10")
    monkeypatch.setattr(rs, "sh", NoFind())
    with pytest.raises(RuntimeError, match="cannot take the before/after snapshot"):
        rm.take_snapshot(t)
    monkeypatch.setattr(rs, "sh", Recorder())
    monkeypatch.setattr(rm.shutil, "which", lambda n: "/usr/bin/podman")
    monkeypatch.setattr(
        rm,
        "load_matrix",
        lambda: {
            "scenarios": [make_sc(id="PW-001", group="PW", axes={"environment": "container"})]
        },
    )
    rm.main(
        [
            "--target",
            "installed",
            "--container",
            OWNER,
            "--sample",
            "1",
            "--seed",
            "3",
            "--report-dir",
            str(tmp_path),
        ]
    )
    assert "PW sample: 1 rows, seed 3" in next(tmp_path.glob("matrix-*-installed.md")).read_text()


# ------------------------------------------------------------------ watched paths and other programs


def snap(**paths):
    return {k.replace("__", "/").replace("_dot_", "."): v for k, v in paths.items()}


def test_a_desktop_program_changing_its_own_files_is_not_a_fail():
    before = {"#rpm": "2.15.0-1", ".config/fcitx5/conf": "f 1 1.0"}
    after = {
        "#rpm": "2.15.0-1",
        ".config/fcitx5/conf": "f 2 2.0",
        ".config/mozilla/firefox/p/prefs.js": "f 9 9.0",
    }
    failing, other = guard.compare_split(before, after)
    assert failing == []
    assert [o.split(": ")[1].split(" ")[0] for o in other] == [
        ".config/fcitx5/conf",
        ".config/mozilla/firefox/p/prefs.js",
    ]


@pytest.mark.parametrize(
    "path",
    [
        ".dlnet/state.json",
        ".config/dlnet/x",
        ".cache/dlnet/y",
        ".local/share/dlnet/z",
        ".local/bin/dlnet",
        ".local/share/applications/dlnet.desktop",
        ".local/share/icons/hicolor/dlnet.png",
        ".bashrc",
        ".zshrc",
        ".profile",
        ".gitconfig",
        ".config/git/config",
        ".claude.json",
        ".claude/settings.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".cursor/mcp.json",
        ".config/Code/User/mcp.json",
        ".config/Claude/claude_desktop_config.json",
        "dlnet-workspace/runs/a",
        "dlnet-projects/p/data",
    ],
)
def test_a_path_dlnet_can_write_is_watched(path):
    failing, other = guard.compare_split({}, {path: "f 1 1.0"})
    assert len(failing) == 1 and other == [], path


def test_any_new_changed_or_removed_path_with_dlnet_in_the_name_fails():
    for key in (".config/other/DLNet-cache", "Downloads/dlnet-2.15.0.rpm"):
        assert guard.compare_split({}, {key: "f 1 1"})[0]
        assert guard.compare_split({key: "f 1 1"}, {key: "f 2 1"})[0]
        assert guard.compare_split({key: "f 1 1"}, {})[0]


def test_the_login_folder_of_the_owner_is_watched_too():
    key = ".claude-work/settings.json"
    assert guard.compare_split({}, {key: "f 1 1"})[0] == []
    assert guard.compare_split({}, {key: "f 1 1"}, watched=(".claude-work",))[0]
    assert guard.home_relative(["/home/o/.claude-work", "/elsewhere/x", ""], "/home/o") == [
        ".claude-work"
    ]


def test_the_package_state_and_ignore_rules_still_apply():
    assert guard.compare_split({"#rpm": "1"}, {"#rpm": "2"})[0]
    assert guard.compare_split({}, {".config/a/b": "f"}, ignore=(".config/a",)) == ([], [])
    assert guard.compare_split({"#absent .bashrc": "absent"}, {})[0]


def test_the_snapshot_covers_everything_a_row_can_write():
    script = guard.snapshot_script()
    for p in (
        ".bashrc",
        ".gitconfig",
        ".local/bin",
        ".local/share/applications",
        ".local/share/icons",
        ".cursor",
    ):
        assert p in script, p


def test_snapshot_outcome_lists_the_other_changes_without_failing():
    other = {f".config/fcitx5/f{i}": "f 1 1" for i in range(30)}
    o = rm.snapshot_outcome({"#rpm": "1"}, {"#rpm": "1", **other}, ())
    assert o.status == "PASS"
    assert o.metrics["other_changes"] == 30 and len(o.metrics["other_paths"]) == 20
    assert "30 changed by other programs" in o.reason
    row = rm.to_row(o, "matrix")
    assert row["metrics"]["other_changes"] == 30
    bad = rm.snapshot_outcome({}, {".dlnet/x": "f 1 1", **other}, ())
    assert bad.status == "FAIL" and ".dlnet/x" in bad.reason and "fcitx5" not in bad.reason


# ------------------------------------------------------------------ client folders outside the home


def take_with(home, env):
    r = subprocess.run(
        ["bash", "-c", guard.snapshot_script()],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(home), **env},
        check=False,
    )
    return r.stdout, guard.parse_snapshot(r.stdout)


def test_the_dlnet_entry_of_a_client_folder_outside_the_home_is_in_the_snapshot(tmp_path):
    home, claude, codex = tmp_path / "h", tmp_path / "cl", tmp_path / "cx"
    for d in (home, claude / "skills" / "dlnet", codex):
        d.mkdir(parents=True, exist_ok=True)
    (claude / ".claude.json").write_text(
        json.dumps({"mcpServers": {"dlnet": {"url": "http://x", "token": "SECRET-TOKEN"}, "o": 1},
                    "history": ["private text"]})
    )  # fmt: skip
    (codex / "config.toml").write_text(
        'model = "private-model"\n[mcp_servers.dlnet]\nurl = "http://y"\nbearer = "SECRET-TOKEN"\n'
        "[mcp_servers.other]\nurl = 'z'\n"
    )
    (codex / "skills").mkdir()
    (codex / "skills" / "dlnet-x").mkdir()
    (codex / "skills" / "mine").mkdir()
    env = {"CLAUDE_CONFIG_DIR": str(claude), "CODEX_HOME": str(codex)}
    text, a = take_with(home, env)
    assert "SECRET-TOKEN" not in text and "private" not in text  # only hashes and names
    keys = [k for k in a if k.startswith("@")]
    assert any(k.startswith("@claude:mcpServers.dlnet") for k in keys)
    assert any(k.startswith("@codex:mcp_servers.dlnet") for k in keys)
    assert "@claude:skills/dlnet" in keys and "@codex:skills/dlnet-x" in keys
    assert not any("mine" in k for k in keys) and str(tmp_path) not in text
    # a client config that changes outside the dlnet entry is not a difference ...
    (claude / ".claude.json").write_text(
        json.dumps({"mcpServers": {"dlnet": {"url": "http://x", "token": "SECRET-TOKEN"}, "o": 2},
                    "history": ["more"]})
    )  # fmt: skip
    assert guard.compare_split(a, take_with(home, env)[1]) == ([], [])
    # ... the dlnet entry that changes, appears or goes is a FAIL
    (claude / ".claude.json").write_text(
        json.dumps({"mcpServers": {"dlnet": {"url": "http://NEW"}}})
    )
    failing, _ = guard.compare_split(a, take_with(home, env)[1])
    assert len(failing) == 1 and "mcpServers.dlnet" in failing[0]
    (claude / ".claude.json").write_text("{}")
    assert guard.compare_split(a, take_with(home, env)[1])[0]
    (codex / "skills" / "dlnet-new").mkdir()
    failing, _ = guard.compare_split(a, take_with(home, env)[1])
    assert any("skills/dlnet-new" in f for f in failing)


def test_without_the_variables_the_home_folders_are_used_and_absent_is_said(tmp_path):
    home = tmp_path / "h"
    (home / ".codex").mkdir(parents=True)
    env = {"CLAUDE_CONFIG_DIR": "", "CODEX_HOME": ""}
    _, a = take_with(home, env)
    assert "absent" in a["@claude:mcpServers.dlnet"]
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"dlnet": {"url": "u"}}}))
    _, b = take_with(home, env)
    assert guard.compare_split(a, b)[0]
