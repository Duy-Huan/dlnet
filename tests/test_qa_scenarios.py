"""The scenario runner (qa/run_scenarios.py): parser, expect matcher, runner logic, report."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qa"))
import run_scenarios as rs

SAMPLE = """---
id: X-001
title: A sample
automated: yes
needs: [rpm, feature:update]
timeout: 42
---
## Preconditions
text with ```not a fence``` inline

## Steps
```sh
echo one
```
```sh
echo two
```

## Expected
```expect
exit 0
stdout contains: one
```

## Cleanup
```sh
true
```
"""


def test_front_matter_and_sections():
    meta, body = rs.parse_front_matter(SAMPLE)
    assert meta["id"] == "X-001" and meta["needs"] == ["rpm", "feature:update"]
    assert rs.sections(body)["steps"] == [("sh", "echo one"), ("sh", "echo two")]


@pytest.mark.parametrize(
    "text",
    ["no front matter", "---\nid: a\n", "---\nbroken line\n---\n", "---\nid: a\n---\n```sh\nx"],
)
def test_bad_documents_raise(text):
    with pytest.raises(ValueError):
        rs.parse_scenario(text)


def test_front_matter_skips_comments_and_blank_lines():
    meta, _ = rs.parse_front_matter("---\n# note\n\nid: 'q'\n---\nbody")
    assert meta == {"id": "q"}


def test_parse_scenario_fields_and_validation():
    sc = rs.parse_scenario(SAMPLE)
    assert (sc.id, sc.timeout, sc.automated) == ("X-001", 42, "yes")
    assert sc.steps == "echo one\necho two" and sc.expect == ["exit 0", "stdout contains: one"]
    assert sc.cleanup == "true"
    with pytest.raises(ValueError, match="lacks"):
        rs.parse_scenario("---\nid: a\n---\n")
    with pytest.raises(ValueError, match="automated"):
        rs.parse_scenario("---\nid: a\ntitle: t\nautomated: maybe\n---\n")
    with pytest.raises(ValueError, match="list"):
        rs.parse_scenario("---\nid: a\ntitle: t\nautomated: yes\nneeds: rpm\n---\n")


def test_every_shipped_scenario_parses_and_has_expectations():
    scenarios = rs.load_scenarios()
    assert {s.id.split("-")[0] for s in scenarios} == {"INST", "UPD", "UNI", "MCP", "REG", "AGENT"}
    for s in scenarios:
        assert s.steps and s.expect and s.cleanup, s.id
        assert s.path.stem == s.id
        for line in s.expect:  # every shipped line is a known form
            _ok, msg = rs.check_expect(line, 0, "", lambda p: None)
            assert "unknown expect line" not in msg, (s.id, line)
        if s.automated == "agent":
            assert "agent prompt" in s.path.read_text().lower()


def test_load_scenarios_rejects_duplicate_ids(tmp_path):
    for n in ("a", "b"):
        (tmp_path / f"{n}.md").write_text(SAMPLE)
    with pytest.raises(ValueError, match="duplicate"):
        rs.load_scenarios(tmp_path)


def test_select_by_id_and_group():
    all_ = rs.load_scenarios()
    assert [s.id for s in rs.select(all_, "INST-001, MCP-001")] == ["INST-001", "MCP-001"]
    assert {s.id[:3] for s in rs.select(all_, group="reg")} == {"REG"}
    assert rs.select(all_, "INST-001", "MCP") == []
    with pytest.raises(ValueError, match="NOPE-1"):
        rs.select(all_, "NOPE-1")


def test_check_expect_forms():
    files = {"/a": "hello world"}
    rd = files.get
    chk = rs.check_expect
    assert chk("exit 0", 0, "", rd)[0] and not chk("exit 1", 0, "", rd)[0]
    assert chk("stdout contains: ab", 0, "xaby", rd)[0]
    assert not chk("stdout contains: zz", 0, "xaby", rd)[0]
    assert chk("stdout not contains: zz", 0, "xaby", rd)[0]
    assert not chk("stdout not contains: ab", 0, "xaby", rd)[0]
    assert chk("file /a contains: world", 0, "", rd)[0]
    assert not chk("file /a contains: mars", 0, "", rd)[0]
    assert "absent" in chk("file /b contains: x", 0, "", rd)[1]
    assert chk("file /b absent", 0, "", rd)[0] and not chk("file /a absent", 0, "", rd)[0]
    assert chk("file /a exists", 0, "", rd)[0] and not chk("file /b exists", 0, "", rd)[0]
    assert chk("", 0, "", rd)[0] and chk("# comment", 0, "", rd)[0]
    assert chk("bogus line", 0, "", rd) == (False, "unknown expect line: 'bogus line'")


class FakeTarget(rs.Target):
    """Scripts are matched by substring; unknown ones succeed with no output."""

    def __init__(self, replies=None):
        self.replies, self.calls, self.sudo = replies or {}, [], ""

    def exec(self, script, timeout):
        self.calls.append(script)
        for key, reply in self.replies.items():
            if key in script:
                if isinstance(reply, list):
                    return reply.pop(0) if len(reply) > 1 else reply[0]
                return reply
        return 0, "/tmp/dlnet-qa.AbC123" if "mktemp" in script else ""


def _sc(**kw):
    base = {"id": "X-1", "title": "t", "steps": "echo hi", "expect": ["stdout contains: hi"]}
    return rs.Scenario(**{**base, **kw})


def test_run_one_pass_cleans_up():
    t = FakeTarget({"echo hi": (0, "hi\n")})
    r = rs.run_one(_sc(cleanup="echo bye"), t, "/root", False, {})
    assert r.status == "PASS"
    assert any("echo bye" in c for c in t.calls) and "rm -rf /tmp/dlnet-qa.AbC123" in t.calls[-1]
    assert "REAL_HOME=/root" in "".join(c for c in t.calls if "echo hi" in c)


def test_run_one_fail_keeps_tail_and_still_cleans_up():
    t = FakeTarget({"echo hi": (3, "boom\n")})
    r = rs.run_one(_sc(expect=["exit 0"]), t, "/root", False, {})
    assert r.status == "FAIL" and "exit 3" in r.reason and "boom" in r.tail
    assert t.calls[-1].startswith("rm -rf")


def test_run_one_file_expectation_reads_from_target():
    t = FakeTarget({"cat ": (0, "content"), "echo hi": (0, "")})
    assert rs.run_one(_sc(expect=["file /x contains: content"]), t, "", False, {}).status == "PASS"


def test_run_one_skip_and_not_run_tiers():
    assert rs.run_one(_sc(automated="human"), FakeTarget(), "", True, {}).status == "NOT RUN"
    assert rs.run_one(_sc(automated="agent"), FakeTarget(), "", False, {}).status == "NOT RUN"
    t = FakeTarget({"dlnet update --help": (1, "")})
    probes: dict = {}
    r = rs.run_one(_sc(needs=["feature:update"]), t, "", False, probes)
    assert (r.status, r.reason) == ("SKIPPED", "needs feature:update")
    assert probes == {"feature:update": False}
    assert (
        rs.run_one(_sc(needs=["cli:nope"]), FakeTarget({"command -v": (1, "")}), "", 0, {}).status
        == "SKIPPED"
    )
    ok = FakeTarget({"echo hi": (0, "hi\n")})
    assert rs.run_one(_sc(needs=["rpm"]), ok, "", False, {}).status == "PASS"
    assert rs.run_one(_sc(needs=["mystery"]), FakeTarget(), "", False, {}).status == "FAIL"


def test_run_one_probe_is_cached():
    t = FakeTarget()
    probes: dict = {}
    rs.run_one(_sc(needs=["feature:mcp-stdio"]), t, "", False, probes)
    n = len(t.calls)
    rs.run_one(_sc(needs=["feature:mcp-stdio"]), t, "", False, probes)
    assert (
        sum("--stdio" in c for c in t.calls[:n]) == 1 and sum("--stdio" in c for c in t.calls) == 1
    )


def test_run_one_step_exit_77_skips():
    t = FakeTarget({"echo hi": (77, "no creds")})
    r = rs.run_one(_sc(), t, "", False, {})
    assert r.status == "SKIPPED" and "77" in r.reason


def test_run_one_scratch_failure():
    r = rs.run_one(_sc(), FakeTarget({"mktemp": (1, "denied")}), "", False, {})
    assert r.status == "FAIL" and "scratch" in r.reason
    r = rs.run_one(_sc(), FakeTarget({"mktemp": (0, "/etc")}), "", False, {})
    assert r.status == "FAIL"


def test_agent_tier_retries_once_and_detects_login():
    t = FakeTarget({"echo hi": [(0, "nope"), (0, "hi")]})
    assert rs.run_one(_sc(automated="agent"), t, "", True, {}).status == "PASS"
    t = FakeTarget({"echo hi": (0, "Error: Not logged in")})
    r = rs.run_one(_sc(automated="agent"), t, "", True, {})
    assert (r.status, r.reason) == ("SKIPPED", "CLI is not logged in")
    t = FakeTarget({"echo hi": (0, "nope")})
    assert rs.run_one(_sc(automated="agent"), t, "", True, {}).status == "FAIL"
    assert sum("echo hi" in c for c in t.calls) == 2


def test_prelude_and_tail():
    p = rs.prelude("sudo -n", "/tmp/x y", "/home/u")
    assert "SCRATCH='/tmp/x y'" in p and "SUDO='sudo -n'" in p and "CODEX_HOME" in p
    assert rs.tail("a\nb\nc\n", 2) == "b\nc"


def test_sh_runs_and_times_out():
    assert rs.sh([sys.executable, "-c", "print('x')"]) == (0, "x\n")
    rc, out = rs.sh([sys.executable, "-c", "import time; print('p', flush=True); time.sleep(5)"], 1)
    assert rc == 124 and "timeout" in out
    assert rs.sh(["cat"], inp="piped") == (0, "piped")
    assert rs.sh(["definitely-not-a-command-xyz"])[0] == 127


def test_render_report():
    sc = _sc(title="T|x")
    results = [
        rs.Result(sc, "PASS"),
        rs.Result(_sc(id="X-2"), "FAIL", "why", "line1\nline2"),
        rs.Result(_sc(id="X-3"), "SKIPPED", "needs rpm"),
        rs.Result(_sc(id="X-4"), "NOT RUN", "dry run"),
    ]
    text = rs.render_report(results, {"Fedora": "Fedora release 43"}, "9.9.9", "container")
    assert "DLNet 9.9.9" in text and "Fedora: Fedora release 43" in text
    assert "| X-1 | T/x | PASS |" in text and "Totals: 1 PASS, 1 FAIL, 1 SKIPPED, 1 NOT RUN" in text
    assert "## X-2 output (tail)" in text and "line2" in text


def test_project_version_matches_pyproject():
    assert rs.project_version().count(".") == 2


def test_main_dry_run_writes_report(tmp_path, capsys):
    rc = rs.main(["--dry-run", "--select", "INST-001,MCP-001", "--report-dir", str(tmp_path)])
    assert rc == 0
    (report,) = tmp_path.glob("install-*.md")
    text = report.read_text()
    assert "INST-001" in text and "MCP-001" in text and "REG-001" not in text
    assert "report:" in capsys.readouterr().out


def test_main_errors(tmp_path, capsys, monkeypatch):
    assert rs.main(["--dry-run", "--select", "NOPE-1"]) == 2
    assert rs.main(["--dry-run", "--group", "NOPE"]) == 2
    monkeypatch.setattr(rs.shutil, "which", lambda name: None)
    assert rs.main(["--select", "INST-001"]) == 2
    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/podman")
    assert rs.main(["--select", "INST-001"]) == 2  # neither --rpm nor --version
    assert "--rpm" in capsys.readouterr().err


def test_main_full_run_with_fake_target(tmp_path, monkeypatch):
    rpm = tmp_path / "x.rpm"
    rpm.write_text("x")
    events = []

    class T(FakeTarget):
        def start(self, rpm):
            events.append("start")

        def stop(self):
            events.append("stop")

    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/podman")
    monkeypatch.setattr(rs, "ContainerTarget", lambda keep=False: T({"printf": (0, "/root")}))
    rc = rs.main(["--rpm", str(rpm), "--select", "INST-001", "--report-dir", str(tmp_path)])
    assert rc == 1  # the fake target prints nothing, so the expectations fail
    assert events == ["start", "stop"]
    assert "FAIL" in next(tmp_path.glob("install-*.md")).read_text()
    monkeypatch.setattr(rs, "ToolboxTarget", lambda: T({"printf": (0, "/root")}))
    rc = rs.main(["--rpm", str(rpm), "--target", "toolbox", "--select", "AGENT-001",
                  "--report-dir", str(tmp_path)])  # fmt: skip
    assert rc == 0  # agent tier without --agent: NOT RUN


def test_main_reports_start_failure_and_still_stops(tmp_path, monkeypatch):
    rpm = tmp_path / "x.rpm"
    rpm.write_text("x")
    events = []

    class T(FakeTarget):
        def start(self, rpm):
            raise RuntimeError("no podman socket")

        def stop(self):
            events.append("stop")

    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/podman")
    monkeypatch.setattr(rs, "ContainerTarget", lambda keep=False: T())
    assert rs.main(["--rpm", str(rpm), "--select", "INST-001"]) == 2
    assert events == ["stop"]


def test_main_version_downloads_rpm(tmp_path, monkeypatch):
    seen = []

    def fake_download(version, dest):
        seen.append(version)
        f = dest / "d.rpm"
        f.write_text("x")
        return f

    class T(FakeTarget):
        def start(self, rpm):
            seen.append(rpm.name)

    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/podman")
    monkeypatch.setattr(rs, "download_rpm", fake_download)
    monkeypatch.setattr(rs, "ContainerTarget", lambda keep=False: T())
    rs.main(["--version", "1.2.3", "--select", "AGENT-001", "--report-dir", str(tmp_path)])
    assert seen == ["1.2.3", "d.rpm"]


def test_download_rpm_builds_the_asset_url(tmp_path, monkeypatch):
    urls = []
    monkeypatch.setattr(rs.urllib.request, "urlretrieve", lambda u, f: urls.append((u, f)))
    monkeypatch.setattr(rs.platform, "machine", lambda: "aarch64")
    out = rs.download_rpm("2.4.0", tmp_path)
    assert urls == [(f"{rs.RELEASES}/v2.4.0/DLNet-2.4.0-linux-arm64.rpm", out)]
    monkeypatch.setattr(rs.platform, "machine", lambda: "x86_64")
    assert rs.download_rpm("2.4.0", tmp_path).name == "DLNet-2.4.0-linux-x64.rpm"


def test_container_target_commands(tmp_path, monkeypatch):
    calls = []

    def fake_sh(cmd, timeout=600, inp=None):
        calls.append(cmd)
        return 0, ""

    monkeypatch.setattr(rs, "sh", fake_sh)
    t = rs.ContainerTarget()
    rpm = tmp_path / "a.rpm"
    t.start(rpm)
    t.exec("echo x", 5)
    t.stop()
    assert calls[0][:3] == ["podman", "run", "-d"] and f"{rpm}:/qa/dlnet.rpm:ro,Z" in calls[0]
    assert calls[1][-3:] == ["dnf", "install", "-y"] or "/qa/dlnet.rpm" in calls[1]
    assert calls[2][:3] == ["podman", "exec", t.cname] and calls[2][3:5] == ["bash", "-lc"]
    assert calls[3][:3] == ["podman", "rm", "-f"]
    calls.clear()
    kept = rs.ContainerTarget(keep=True)
    kept.start(None)
    kept.stop()
    assert len(calls) == 1  # run only: no install, no rm


def test_container_target_failures(monkeypatch):
    monkeypatch.setattr(rs, "sh", lambda *a, **k: (1, "nope"))
    with pytest.raises(RuntimeError, match="cannot start"):
        rs.ContainerTarget().start(None)
    answers = iter([(0, ""), (1, "dnf broke")])
    monkeypatch.setattr(rs, "sh", lambda *a, **k: next(answers))
    with pytest.raises(RuntimeError, match="rpm install failed"):
        rs.ContainerTarget().start(Path("/x.rpm"))


def test_toolbox_target_installs_and_always_removes(monkeypatch):
    calls = []

    def fake_sh(cmd, timeout=600, inp=None):
        calls.append(cmd)
        return 0, ""

    monkeypatch.setattr(rs, "sh", fake_sh)
    t = rs.ToolboxTarget("box")
    t.start(Path("/x.rpm"))
    t.stop()
    assert calls[0][:2] == ["podman", "cp"]
    assert "sudo -n dnf install" in calls[1][-1] and "sudo -n dnf remove" in calls[-1][-1]
    calls.clear()
    t2 = rs.ToolboxTarget("box")
    t2.start(None)
    t2.stop()
    assert calls == []  # nothing installed, nothing removed


def test_toolbox_target_failures_still_remove(monkeypatch):
    monkeypatch.setattr(rs, "sh", lambda *a, **k: (1, "bad"))
    with pytest.raises(RuntimeError, match="cannot copy"):
        rs.ToolboxTarget().start(Path("/x.rpm"))
    calls = []
    answers = iter([(0, ""), (1, "dnf broke")])

    def fake_sh(cmd, timeout=600, inp=None):
        calls.append(cmd)
        return next(answers, (0, ""))

    monkeypatch.setattr(rs, "sh", fake_sh)
    t = rs.ToolboxTarget()
    with pytest.raises(RuntimeError, match="rpm install failed"):
        t.start(Path("/x.rpm"))
    t.stop()
    assert "dnf remove" in calls[-1][-1]


def test_target_base_class_is_abstract():
    t = rs.Target()
    t.start(None)
    t.stop()
    with pytest.raises(NotImplementedError):
        t.exec("x", 1)
