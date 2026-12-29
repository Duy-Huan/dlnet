"""The stress runner (qa/stress/run_stress.py): selection, thresholds, verdicts and the report.

None of this needs podman: the container is replaced by a scripted fake target. The in-container
rows (qa/stress/support/stress_rows.py) only get their pure helpers tested here.
"""

import ast
import json
import sys
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent
STRESS = ROOT / "qa" / "stress"
sys.path.insert(0, str(STRESS))
sys.path.insert(0, str(ROOT / "qa"))
sys.path.insert(0, str(ROOT / "qa" / "matrix" / "support"))
sys.path.insert(0, str(STRESS / "support"))

import run_stress as rs
import stress_rows as rows

# ------------------------------------------------------------------ the threshold parser


def test_parse_thresholds_reads_sections_scalars_and_comments():
    text = (
        "# top comment\n"
        "S1:\n"
        "  designs: 8   # trailing comment\n"
        "  ratio: 0.5\n"
        "  flag: true\n"
        "  off: false\n"
        "  memory: 8g\n"
        '  quoted: "a: b"\n'
        "\n"
        "S2:\n"
        "  rss_growth_pct_max: 10\n"
    )
    got = rs.parse_thresholds(text)
    assert got["S1"] == {
        "designs": 8,
        "ratio": 0.5,
        "flag": True,
        "off": False,
        "memory": "8g",
        "quoted": "a: b",
    }
    assert got["S2"] == {"rss_growth_pct_max": 10}


@pytest.mark.parametrize(
    "text, why",
    [
        ("  key: 1\n", "outside a section"),
        ("S1:\n  novalue\n", "not `key: value`"),
        ("S1:\n  a: 1\n  a: 2\n", "duplicate"),
        ("S1:\nS1:\n", "duplicate section"),
        ("no colon here\n", "not a section"),
    ],
)
def test_parse_thresholds_rejects_malformed_text(text, why):
    with pytest.raises(ValueError, match=why):
        rs.parse_thresholds(text)


def test_committed_thresholds_cover_every_scenario():
    th = rs.load_thresholds(rs.THRESHOLDS)
    assert set(th) == {s.id for s in rs.SCENARIOS} == {f"S{i}" for i in range(1, 16)}
    for sid, section in th.items():
        params, limits = rs.split_limits(section)
        assert limits, f"{sid} has no pass/fail limit"
        assert all(k.endswith(("_max", "_min")) for k in limits)
        assert not any(k.endswith(("_max", "_min")) for k in params)


def test_every_parameter_a_row_reads_is_in_the_thresholds():
    """S8 read `hsi_shape`, which only S4 had: the 2 h row died in its first second (2.10.1 QA)."""
    th = rs.load_thresholds(rs.THRESHOLDS)
    src = (STRESS / "support" / "stress_rows.py").read_text(encoding="utf-8")
    injected = {"dashboard_port", "mcp_port"}  # added by run_stress.py for every row
    seen = {}
    for fn in ast.parse(src).body:
        sid = getattr(fn, "name", "").upper()
        if sid in th:
            seen[sid] = {
                n.slice.value for n in ast.walk(fn)
                if isinstance(n, ast.Subscript) and getattr(n.value, "id", "") == "P"
            }  # fmt: skip
            assert seen[sid] - injected <= set(th[sid]), sid
    assert seen["S8"] >= {"hsi_shape", "budget_s"} and len(seen) == 14  # all but S7


def test_split_limits_separates_parameters_from_limits():
    params, limits = rs.split_limits({"calls": 200, "five_xx_max": 0, "ok_min": 3})
    assert params == {"calls": 200}
    assert limits == {"five_xx_max": 0, "ok_min": 3}


def test_ports_are_the_2_10_defaults():
    assert (rs.DASHBOARD_PORT, rs.MCP_PORT) == (8780, 8781)


# ------------------------------------------------------------------ selection


def test_scenarios_are_s1_to_s15_with_long_soak_and_gpu_rows():
    assert [s.id for s in rs.SCENARIOS] == [f"S{i}" for i in range(1, 16)]
    assert {s.id for s in rs.SCENARIOS if s.long} == {"S2", "S8"}
    assert {s.id for s in rs.SCENARIOS if s.soak} == {"S15"}
    assert {s.id for s in rs.SCENARIOS if s.gpu} == {"S10"}


def test_select_default_skips_nothing_but_marks_long_rows():
    chosen = rs.select_scenarios(None)
    assert [s.id for s in chosen] == [f"S{i}" for i in range(1, 16)]


def test_select_by_id_keeps_the_scenario_order():
    assert [s.id for s in rs.select_scenarios("S4, S1")] == ["S1", "S4"]


def test_select_unknown_id_is_an_error():
    with pytest.raises(ValueError, match="unknown scenario id.*S99"):
        rs.select_scenarios("S1,S99")


# ------------------------------------------------------------------ markers and verdict


OUT = """noise
BAD S3 wrong token accepted: call 7
METRIC five_xx=0
METRIC api_p95_ms=123.5
METRIC note=text
METRIC broken
OK something
S3 DONE ok=1 bad=1
"""


def test_parse_markers_collects_metrics_bad_lines_and_done():
    m, bad, done = rs.parse_markers(OUT)
    assert m == {"five_xx": 0, "api_p95_ms": 123.5, "note": "text"}
    assert bad == ["S3 wrong token accepted: call 7"]
    assert done is True
    assert rs.parse_markers("nothing")[2] is False


def test_judge_passes_when_every_limit_holds():
    st, why = rs.judge({"five_xx_max": 0, "ok_min": 2}, {"five_xx": 0, "ok": 2}, [], True, 0)
    assert (st, why) == ("PASS", [])


def test_judge_reports_each_broken_limit_missing_metric_and_bad_line():
    limits = {"five_xx_max": 0, "ok_min": 3, "gone_max": 1, "text_max": 1}
    st, why = rs.judge(limits, {"five_xx": 2, "ok": 1, "text": "x"}, ["boom"], True, 0)
    assert st == "FAIL"
    joined = "\n".join(why)
    assert "five_xx = 2 exceeds max 0" in joined
    assert "ok = 1 is below min 3" in joined
    assert "gone: metric not reported" in joined
    assert "text: not a number" in joined
    assert "boom" in joined


def test_judge_fails_when_the_script_never_finished_or_crashed():
    st, why = rs.judge({}, {}, [], False, 1)
    assert st == "FAIL"
    assert any("did not finish" in w for w in why)
    st, why = rs.judge({}, {}, [], True, 3)
    assert st == "FAIL" and any("exit code 3" in w for w in why)


# ------------------------------------------------------------------ the chain of releases


def test_chain_versions_takes_the_two_releases_before_the_version(tmp_path):
    for v in ("2.8.0", "2.9.0", "2.9.1", "2.10.0", "2.10.1"):
        (tmp_path / f"v{v}.md").write_text("x", encoding="utf-8")
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    assert rs.chain_versions("2.10.0", tmp_path) == ("2.9.0", "2.9.1")
    with pytest.raises(ValueError, match="needs two earlier releases"):
        rs.chain_versions("2.9.0", tmp_path)
    with pytest.raises(ValueError, match="needs two earlier releases"):
        rs.chain_versions("2.8.0", tmp_path)


def test_chain_versions_is_numeric_not_alphabetic(tmp_path):
    for v in ("2.9.0", "2.10.0", "2.11.0"):
        (tmp_path / f"v{v}.md").write_text("x", encoding="utf-8")
    assert rs.chain_versions("2.11.0", tmp_path) == ("2.9.0", "2.10.0")


# ------------------------------------------------------------------ container arguments


def test_container_args_per_scenario():
    th = rs.load_thresholds(rs.THRESHOLDS)
    p4, _ = rs.split_limits(th["S4"])
    assert rs.container_args("S4", p4, None)[:2] == ["--memory", p4["memory"]]
    assert rs.container_args("S4", p4, "2g")[:2] == ["--memory", "2g"]
    p6, _ = rs.split_limits(th["S6"])
    args = rs.container_args("S6", p6, None)
    assert "--tmpfs" in args and f"size={p6['disk_mb']}m" in args[args.index("--tmpfs") + 1]
    assert rs.container_args("S1", {}, None) == []
    assert rs.container_args("S3", {}, "4g") == ["--memory", "4g"]


# ------------------------------------------------------------------ report


def _result(sid, status, reason="", metrics=None):
    sc = next(s for s in rs.SCENARIOS if s.id == sid)
    return rs.Outcome(sc, status, reason, metrics or {}, "tail line", "full log")


def test_render_report_has_a_table_thresholds_metrics_and_failure_tails():
    th = rs.load_thresholds(rs.THRESHOLDS)
    res = [
        _result("S3", "PASS", "12s", {"five_xx": 0}),
        _result("S6", "FAIL", "disk: traceback | seen", {"tracebacks": 1}),
        _result("S2", "SKIPPED", "long: pass --long"),
    ]
    text = rs.render_report(res, {"dlnet": "dlnet 2.10.0"}, "2.10.0", "container", "2026-12-23", th)
    assert text.startswith("# Stress run - DLNet 2.10.0 on container")
    assert "dlnet: dlnet 2.10.0" in text
    assert "Totals: 1 PASS, 1 FAIL, 1 SKIPPED" in text
    assert "| S3 | " in text and "| PASS |" in text
    assert "traceback / seen" in text  # a pipe would break the table
    assert "five_xx_max" in text  # the thresholds are in the report
    assert "## FAIL S6" in text and "tail line" in text
    assert "five_xx=0" in text


# ------------------------------------------------------------------ main (dry run and fake target)


def test_dry_run_lists_s1_to_s15_with_their_thresholds(tmp_path, capsys):
    rc = rs.main(["--dry-run", "--version", "2.10.0", "--report-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    for i in range(1, 16):
        assert f"S{i} " in out
    assert "five_xx_max" in out and "long" in out
    report = (tmp_path / "stress.md").read_text(encoding="utf-8")
    assert report.count("| S") == 15
    assert "DRY RUN" in report


def test_dry_run_select_and_bad_select(tmp_path, capsys):
    assert rs.main(["--dry-run", "--select", "S1,S4", "--report-dir", str(tmp_path)]) == 0
    assert "S3 " not in capsys.readouterr().out
    assert rs.main(["--dry-run", "--select", "S99", "--report-dir", str(tmp_path)]) == 2
    assert "unknown scenario" in capsys.readouterr().err


def test_duration_and_memory_override_parameters():
    th = rs.load_thresholds(rs.THRESHOLDS)
    p = rs.effective_params("S2", th["S2"], duration=90, memory=None)
    assert p["duration_s"] == 90
    p8 = rs.effective_params("S8", th["S8"], duration=90, memory=None)
    assert p8["budget_s"] == 90
    p4 = rs.effective_params("S4", th["S4"], duration=90, memory="2g")
    assert p4["memory"] == "2g"
    assert rs.effective_params("S1", th["S1"], 90, None) == rs.split_limits(th["S1"])[0]


OK_S3 = (
    "METRIC five_xx=0\nMETRIC wrong_accepted=0\nMETRIC right_rejected=0\n"
    "METRIC transport_errors=0\nS3 DONE ok=1 bad=0\n"
)


class FakeTarget:
    """Stands in for ContainerTarget: scripted answers for exec, recorded calls."""

    instances: ClassVar[list] = []
    script = OK_S3
    rc = 0
    fail_start = False

    def __init__(self, *a, run_args=(), **kw):
        self.run_args, self.calls, self.stopped = list(run_args), [], False
        FakeTarget.instances.append(self)

    def start(self, pkgs, install_rpm=True):
        if FakeTarget.fail_start:
            raise RuntimeError("cannot start")
        self.calls.append(("start", sorted(pkgs), install_rpm))

    versions: ClassVar[list] = []
    probe_out = "OK a\nUPGRADE DONE ok=1 bad=0\n"

    def exec(self, script, timeout):
        self.calls.append(("exec", script))
        if script == "dlnet --version":
            return 0, f"dlnet {FakeTarget.versions.pop(0)}\n"
        if "upgrade_probe.py" in script:
            return 0, FakeTarget.probe_out
        return FakeTarget.rc, FakeTarget.script

    def upload(self, src, dest):
        self.calls.append(("upload", str(dest)))

    def download(self, src, dest):
        self.calls.append(("download", src))

    def stop(self):
        self.stopped = True


@pytest.fixture
def fake(monkeypatch, tmp_path):
    FakeTarget.instances = []
    FakeTarget.script = OK_S3
    FakeTarget.rc, FakeTarget.fail_start = 0, False
    FakeTarget.versions = ["2.9.1", "2.10.0"]
    FakeTarget.probe_out = "OK a\nUPGRADE DONE ok=1 bad=0\n"
    monkeypatch.setattr(rs, "ContainerTarget", FakeTarget)
    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/podman")
    rpm = tmp_path / "DLNet-2.10.0-linux-x64.rpm"
    rpm.write_bytes(b"rpm")
    return rpm


def test_main_runs_a_selected_row_on_a_fresh_container_and_reports_pass(fake, tmp_path, capsys):
    rc = rs.main(
        ["--rpm", str(fake), "--version", "2.10.0", "--select", "S3", "--report-dir", str(tmp_path)]
    )
    assert rc == 0
    assert len(FakeTarget.instances) == 1 and FakeTarget.instances[0].stopped
    report = (tmp_path / "stress.md").read_text(encoding="utf-8")
    assert "| S3 |" in report and "PASS" in report
    assert "S3 ->" in capsys.readouterr().out


def test_main_a_failing_limit_is_exit_1_and_writes_the_log(fake, tmp_path):
    FakeTarget.script = OK_S3.replace("five_xx=0", "five_xx=3")
    rc = rs.main(["--rpm", str(fake), "--select", "S3", "--report-dir", str(tmp_path)])
    assert rc == 1
    assert "five_xx = 3 exceeds max 0" in (tmp_path / "stress.md").read_text(encoding="utf-8")
    assert (tmp_path / "stress-logs" / "S3.log").is_file()


def test_main_long_rows_are_skipped_without_long(fake, tmp_path):
    rc = rs.main(["--rpm", str(fake), "--select", "S2", "--report-dir", str(tmp_path)])
    assert rc == 0
    assert not FakeTarget.instances
    assert "SKIPPED" in (tmp_path / "stress.md").read_text(encoding="utf-8")


def test_main_long_rows_run_with_long_and_a_short_duration(fake, tmp_path):
    FakeTarget.script = (
        "METRIC rss_growth_pct=1\nMETRIC api_p95_ms=10\nMETRIC errors=0\nS2 DONE ok=1 bad=0\n"
    )
    rc = rs.main(
        [
            "--rpm",
            str(fake),
            "--select",
            "S2",
            "--long",
            "--duration",
            "60",
            "--report-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    ran = [c[1] for c in FakeTarget.instances[0].calls if c[0] == "exec"]
    assert any('"duration_s": 60' in c for c in ran)


def test_main_passes_memory_to_the_container(fake, tmp_path):
    FakeTarget.script = "S4 DONE ok=1 bad=0\nMETRIC tracebacks=0\nMETRIC crashes=0\n"
    rs.main(["--rpm", str(fake), "--select", "S4", "--memory", "3g", "--report-dir", str(tmp_path)])
    assert FakeTarget.instances[0].run_args[:2] == ["--memory", "3g"]


def test_main_a_container_that_cannot_start_is_a_fail_row_not_a_crash(fake, tmp_path):
    FakeTarget.fail_start = True
    rc = rs.main(["--rpm", str(fake), "--select", "S3", "--report-dir", str(tmp_path)])
    assert rc == 1
    assert "cannot start" in (tmp_path / "stress.md").read_text(encoding="utf-8")
    assert FakeTarget.instances[0].stopped


def test_main_errors(fake, tmp_path, capsys, monkeypatch):
    assert rs.main(["--select", "S3", "--report-dir", str(tmp_path)]) == 2  # no rpm, no version
    assert "give --rpm" in capsys.readouterr().err
    assert rs.main(["--rpm", str(tmp_path / "nope.rpm"), "--report-dir", str(tmp_path)]) == 2
    monkeypatch.setattr(rs.shutil, "which", lambda name: None)
    assert rs.main(["--rpm", str(fake), "--report-dir", str(tmp_path)]) == 2
    assert "podman is not installed" in capsys.readouterr().err


def test_main_s7_needs_the_two_previous_rpms(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rs, "RELEASES_DIR", tmp_path / "none")
    rc = rs.main(["--rpm", str(fake), "--select", "S7", "--report-dir", str(tmp_path)])
    assert rc == 1
    assert "needs two earlier releases" in (tmp_path / "stress.md").read_text(encoding="utf-8")


def test_main_s7_downloads_the_chain_and_installs_it(fake, tmp_path, monkeypatch):
    rel = tmp_path / "rel"
    rel.mkdir()
    for v in ("2.9.0", "2.9.1", "2.10.0"):
        (rel / f"v{v}.md").write_text("x", encoding="utf-8")
    monkeypatch.setattr(rs, "RELEASES_DIR", rel)
    got = []

    def download(version, dest):
        got.append(version)
        p = Path(dest) / f"DLNet-{version}-linux-x64.rpm"
        p.write_bytes(b"x")
        return {"rpm": p}

    monkeypatch.setattr(rs.rm, "download_assets", download)
    rc = rs.main(
        ["--rpm", str(fake), "--version", "2.10.0", "--select", "S7", "--report-dir", str(tmp_path)]
    )
    assert rc == 0
    assert got == ["2.9.0", "2.9.1"]
    uploads = [c[1] for c in FakeTarget.instances[0].calls if c[0] == "upload"]
    assert any("chain-0" in u for u in uploads) and any("chain-2" in u for u in uploads)


def test_the_chain_is_copied_from_a_folder_the_host_sees(tmp_path, monkeypatch):
    """S7 of the 2.19.2 run: `podman cp` runs on the host, which has no cache of a sandboxed session."""
    monkeypatch.setattr(rs, "chain_versions", lambda *a: ("2.9.0", "2.9.1"))

    def download(version, dest):
        (Path(dest) / f"{version}.rpm").write_bytes(b"old")
        return {"rpm": Path(dest) / f"{version}.rpm"}

    monkeypatch.setattr(rs.rm, "download_assets", download)
    cache, run = tmp_path / "cache", tmp_path / "run"
    cache.mkdir()
    run.mkdir()
    (cache / "DLNet-2.10.0-linux-x64.rpm").write_bytes(b"new")
    chain, why = rs.fetch_chain("2.10.0", cache / "DLNet-2.10.0-linux-x64.rpm", run)
    assert not why and all(run in p.parents for p in chain)
    assert chain[-1].name == "DLNet-2.10.0-linux-x64.rpm" and chain[-1].read_bytes() == b"new"


def test_the_clock_library_is_found_where_fedora_puts_it(tmp_path):
    assert rows.faketime_library(str(tmp_path)) is None
    new = tmp_path / "libfaketime.so.1"
    new.touch()
    assert rows.faketime_library(str(tmp_path)) == new
    old = tmp_path / "faketime" / "libfaketime.so.1"
    old.parent.mkdir()
    old.touch()
    assert rows.faketime_library(str(tmp_path)) == old


def test_main_s7_missing_old_asset_is_a_fail_row(fake, tmp_path, monkeypatch):
    rel = tmp_path / "rel"
    rel.mkdir()
    for v in ("2.9.0", "2.9.1", "2.10.0"):
        (rel / f"v{v}.md").write_text("x", encoding="utf-8")
    monkeypatch.setattr(rs, "RELEASES_DIR", rel)
    monkeypatch.setattr(rs.rm, "download_assets", lambda version, dest: {})
    rc = rs.main(
        ["--rpm", str(fake), "--version", "2.10.0", "--select", "S7", "--report-dir", str(tmp_path)]
    )
    assert rc == 1
    assert "has no rpm asset" in (tmp_path / "stress.md").read_text(encoding="utf-8")


def test_main_downloads_assets_for_a_version(fake, tmp_path, monkeypatch):
    seen = []

    def download(version, dest):
        seen.append(version)
        return {"rpm": fake}

    monkeypatch.setattr(rs.rm, "download_assets", download)
    rc = rs.main(["--version", "2.10.0", "--select", "S3", "--report-dir", str(tmp_path)])
    assert rc == 0 and seen == ["2.10.0"]


# ------------------------------------------------------------------ pure helpers of the in-container rows


def test_p95_and_rss_growth_helpers():
    assert rows.percentile([], 95) == 0.0
    assert rows.percentile([5.0], 95) == 5.0
    assert rows.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert rows.rss_growth_pct([100, 100, 100, 100]) == 0.0
    assert rows.rss_growth_pct([100, 110, 120, 130, 140, 150]) == pytest.approx(50.0)
    assert rows.rss_growth_pct([]) == 0.0


def test_metrics_lines_validation_helper():
    good = '{"epoch": 1, "val": 0.5}\n{"epoch": 2, "val": 0.6}\n{"final": {"test": 0.4}}\n'
    ok, why = rows.check_metrics_text(good)
    assert ok and why == ""
    ok, why = rows.check_metrics_text('{"epoch": 1}\n{"epoch": 1}\n')
    assert not ok and "epoch 1 repeats" in why
    ok, why = rows.check_metrics_text('{"epoch": 1}\n{"epoch": 3}\n')
    assert not ok and "gap" in why
    ok, why = rows.check_metrics_text('{"epoch": 1}\n{"epo')
    assert not ok and "not JSON" in why
    ok, why = rows.check_metrics_text("")
    assert ok


def test_clear_error_helper():
    assert rows.is_clear_failure(0, "all fine")
    assert rows.is_clear_failure(2, "error E-DATA-MISSING: no file")
    assert not rows.is_clear_failure(1, "Traceback (most recent call last)\nboom")
    assert not rows.is_clear_failure(139, "Segmentation fault")
    assert not rows.is_clear_failure(137, "")
    assert not rows.is_clear_failure(1, "something odd happened")


def test_support_script_is_valid_python_and_names_every_scenario():
    src = (STRESS / "support" / "stress_rows.py").read_text(encoding="utf-8")
    compile(src, "stress_rows.py", "exec")
    for i in (1, 2, 3, 4, 5, 6, 8):  # S7 is driven by the runner (rpm upgrades replace the Python)
        assert f"def s{i}(" in src
    assert "def s7(" not in src


def test_json_params_roundtrip():
    p = json.loads(rs.params_json({"a": 1, "b": "x"}))
    assert p == {"a": 1, "b": "x"}


def test_check_verdict_flags_a_win_the_rule_would_refuse():
    ok = {"beats_reference": True, "val_margin": 0.05, "val_noise": 0.01, "test_margin": 0.04,
          "test_noise": 0.02, "single_seed": False, "leaky_split": False, "test_optimistic": False}  # fmt: skip
    assert rows.check_verdict(ok) == []
    assert rows.check_verdict({"beats_reference": False}) == []
    bad = {**ok, "val_margin": 0.0, "test_margin": 0.0, "single_seed": True, "leaky_split": True,
           "test_optimistic": True, "indicative_win": True}  # fmt: skip
    assert len(rows.check_verdict(bad)) == 6


def test_versions_of_reads_rpm_names_and_falls_back():
    got = rs.versions_of([Path("DLNet-2.9.0-linux-x64.rpm"), Path("custom.rpm")], "2.10.0")
    assert got == ["2.9.0", "2.10.0"]


def test_run_update_chain_all_steps_ok():
    FakeTarget.versions = ["2.9.1", "2.10.0"]
    FakeTarget.probe_out = "OK a\n"
    t = FakeTarget()
    rc, out = rs.run_update_chain(t, ["2.9.0", "2.9.1", "2.10.0"], "dnf", 60)
    assert rc == 0
    m, bad, done = rs.parse_markers(out)
    assert (m["steps_failed"], m["tracebacks"], bad, done) == (0, 0, [], True)
    cmds = [c[1] for c in t.calls if c[0] == "exec"]
    assert "dnf install -y /tmp/dlnet-chain-2.rpm" in cmds
    assert not any("dlnet update" in c for c in cmds)


def test_run_update_chain_via_dlnet_and_failures_are_counted():
    FakeTarget.versions = ["2.9.1", "2.9.1"]  # the last update did not take
    FakeTarget.probe_out = "BAD the old trial lists: x\nTraceback (most recent call last)\n"
    t = FakeTarget()
    FakeTarget.rc = 1  # every dnf / dlnet command fails
    _, out = rs.run_update_chain(t, ["2.9.0", "2.9.1", "2.10.0"], "dlnet", 60)
    m, bad, _ = rs.parse_markers(out)
    assert m["steps_failed"] >= 5 and m["tracebacks"] == 3
    assert any("dlnet reports" in b for b in bad) and any("the old trial lists" in b for b in bad)
    assert any("dlnet update --yes" in c[1] for c in t.calls if c[0] == "exec")


def test_run_update_chain_probe_bad_lines_fail_the_row():
    FakeTarget.versions = ["2.9.1", "2.10.0"]
    FakeTarget.probe_out = "BAD sweeps list: boom\n"
    FakeTarget.rc = 0
    _, out = rs.run_update_chain(FakeTarget(), ["2.9.0", "2.9.1", "2.10.0"], "dnf", 60)
    st, why = rs.judge({"steps_failed_max": 0}, *rs.parse_markers(out), 0)
    assert st == "FAIL" and any("sweeps list" in w for w in why)


# ------------------------------------------------------------------ S1 counting (recorded from the real tools)


def test_s1_reads_the_jobs_the_real_tool_lists_and_the_start_order_from_the_job_records(tmp_path):
    import sys as _sys
    import time

    from dlnet import service

    ws = service.Workspace(tmp_path / "ws")
    jobs = service.Jobs(ws)
    made = [jobs.submit("demo", [_sys.executable, "-c", "pass"]) for _ in range(3)]
    assert all(j.done.wait(30) for j in made)
    ids = [j.id for j in made]
    reply = json.dumps({"jobs": jobs.listing(500)})  # what `dlnet_jobs` returns (see mcp_tools.py)
    assert rows.listed_job_ids(reply) == set(ids)  # the row once read `id`: every job was "lost"
    times = rows.start_times(ws.root / "jobs", ids)
    assert all(t > 0 for t in times) and times == sorted(times)
    assert rows.order_violations(ids, times) == 0
    assert rows.order_violations(ids, times[::-1]) == 0 or max(times) - min(times) <= 1.0
    now = time.time()
    assert rows.order_violations(["a", "b"], [now + 5, now]) == 1
    assert rows.start_times(ws.root / "jobs", ["missing"]) == [0.0]
    assert rows.listed_job_ids("not json") == set()


def test_filling_the_disk_ends_quietly_when_only_a_part_of_the_last_block_fits(tmp_path):
    """S6 stopped before it tried DLNet: the file object kept the part of the block that did not
    fit and wrote it again when it was closed, which raised a second time (QA of 2.15.0)."""
    import resource

    size = 2 * 65536 - 4096  # what is left of the last block goes into the buffer of a file object
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
    try:
        rows.fill_disk(tmp_path / "filler.bin")
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert (tmp_path / "filler.bin").stat().st_size == size


def test_results_json_carries_the_measurements(tmp_path):
    out = tmp_path / "rows.json"
    assert (
        rs.main(
            [
                "--dry-run",
                "--select",
                "S1,S4",
                "--report-dir",
                str(tmp_path),
                "--results-json",
                str(out),
            ]
        )
        == 0
    )
    rows = json.loads(out.read_text())["rows"]
    assert [r["id"] for r in rows] == ["S1", "S4"] and {r["stage"] for r in rows} == {"stress"}
    o = rs.Outcome(rs.BY_ID["S3"], "PASS", "12s", {"p95_ms": 3.5}, seconds=12.0)
    assert rs.to_row(o) == {
        "id": "S3",
        "state": "PASS",
        "stage": "stress",
        "seconds": 12.0,
        "reason": "12s",
        "metrics": {"p95_ms": 3.5},
    }


def test_an_unfinished_row_says_where_it_stopped():
    out = "METRIC a=1\nfilling the disk\nOSError: [Errno 28] No space left on device\n"
    status, why = rs.judge({}, {"a": 1}, [], False, 1, out)
    assert status == "FAIL"
    text = " ".join(why)
    assert (
        "did not finish" in text
        and "No space left on device" in text
        and "filling the disk" in text
    )
    assert rs.judge({}, {}, [], True, 0, out)[0] == "PASS"  # a finished row needs no tail


# ------------------------------------------------------------------ the rows of milestone 2


def rows_module():
    sys.path.insert(0, str(ROOT / "qa" / "matrix" / "support"))
    sys.path.insert(0, str(STRESS / "support"))
    import stress_rows

    return stress_rows


def test_every_new_row_has_thresholds_and_a_function():
    th = rs.load_thresholds(rs.THRESHOLDS)
    rows = rows_module()
    for n in range(9, 16):
        assert f"S{n}" in th and f"S{n}" in rows.ROWS and f"S{n}" in rs.BY_ID
        _, limits = rs.split_limits(th[f"S{n}"])
        assert limits, f"S{n} has no limit"


def test_soak_gpu_and_long_rows_need_their_flag(tmp_path):
    out = tmp_path / "r.json"
    assert (
        rs.main(
            [
                "--dry-run",
                "--select",
                "S10,S15",
                "--report-dir",
                str(tmp_path),
                "--results-json",
                str(out),
            ]
        )
        == 0
    )
    assert {r["id"] for r in json.loads(out.read_text())["rows"]} == {"S10", "S15"}
    assert rs.container_args("S10", {}, None)[:2] == ["--device", "nvidia.com/gpu=all"]
    assert rs.container_args("S9", {}, None) == []
    assert rs.effective_params("S15", {"duration_s": 21600}, 90, None)["duration_s"] == 90


def test_a_row_that_cannot_run_here_says_skip():
    assert (
        rs.skip_reason("noise\nSKIP no CUDA device is visible\nS10 DONE ok=0 bad=0")
        == "no CUDA device is visible"
    )
    assert rs.skip_reason("S10 DONE ok=1 bad=0") == ""


def test_duration_problems_find_negative_and_absurd_times():
    rows = rows_module()
    ok = {"status": "succeeded", "elapsed_s": 12.5, "epochs": [{"seconds": 1.0}], "id": "t"}
    assert rows.duration_problems(ok) == []
    bad = {"elapsed_s": -3600, "epochs": [{"seconds": 1.0}, {"duration": 9e9}], "created": 1e12}
    got = rows.duration_problems(bad)
    assert (
        "elapsed_s=-3600" in got and any("epochs[1].duration" in g for g in got) and len(got) == 2
    )


def test_cut_file_and_judge_command(tmp_path):
    rows = rows_module()
    f = tmp_path / "a.json"
    f.write_text('{"a": 1234567890}')
    assert rows.cut_file(f, "half") == 17 and len(f.read_bytes()) == 8
    rows.cut_file(f, "empty")
    assert f.read_bytes() == b""
    assert rows.judge_command(0, "") == "" and rows.judge_command(2, "error: bad file") == ""
    assert rows.judge_command(2, "  ") == "it failed silently"
    assert (
        rows.judge_command(1, "Traceback (most recent call last):")
        == "a traceback reached the user"
    )
    assert rows.judge_command(124, "x") == "it hung"


def test_the_flaky_server_misbehaves_in_its_three_ways():
    import socket

    rows = rows_module()
    got = {}
    for mode in ("refuse", "stall", "cut"):
        srv = rows.FlakyServer(mode)
        srv.start()
        c = socket.create_connection(("127.0.0.1", srv.port), timeout=3)
        c.settimeout(1.5)
        try:
            got[mode] = c.recv(100)
        except TimeoutError:
            got[mode] = "stalled"
        c.close()
        srv.close()
    assert (
        got["refuse"] == b""
        and got["stall"] == "stalled"
        and got["cut"].startswith(b"HTTP/1.1 200")
    )


def test_an_unfinished_row_without_skip_is_still_a_fail():
    assert rs.judge({}, {}, [], False, 0, "no marker here")[0] == "FAIL"


def test_two_digit_rows_finish_with_their_done_line():
    assert rs.parse_markers("S11 DONE ok=3 bad=0")[2] is True
    assert rs.parse_markers("S1 DONE ok=3 bad=0")[2] is True
    assert rs.parse_markers("S1 DONEx")[2] is False
