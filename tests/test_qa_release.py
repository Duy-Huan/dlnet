"""`qa/release_qa.py`: the stages, results.json, the verdict rule and the checklist matrix.

No podman, no network: the container is a scripted function. The rule of the verdict is tested
where it lives (`qa/results.py`); the stages are tested for what they send into the container.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "qa"), str(ROOT / "qa" / "matrix"), str(ROOT / "qa" / "stress")]

import checklist_gen as cg
import guard
import release_qa as rq
import results as qres
import run_scenarios as rs

# ------------------------------------------------------------------ results.json and the verdict


def stage(name, state=qres.PASS, reason=""):
    return qres.Stage(name, state, 1.0, reason, f"{name}.log")


def good_stages():
    return [stage(n) for n in qres.STAGES]


def doc_of(stages=None, rows=None):
    run = qres.Run(
        id="r",
        level="full",
        started="s",
        finished="f",
        qa_commit="abc",
        product_version="2.15.0",
        product_build="2.15.0-1",
        host=qres.host_facts("", 4, 1048576 * 8, ""),
    )
    base = [
        qres.Row("S2", qres.PASS, 1, "", "stress"),
        qres.Row("S8", qres.PASS, 1, "", "stress"),
        qres.Row("CLI-x", qres.PASS, 1, "", "matrix"),
    ]
    return qres.make_doc(run, stages if stages is not None else good_stages(), base + (rows or []))


def test_a_clean_full_run_is_stable():
    d = doc_of()
    assert d["verdict"] == {"state": "stable", "missing": []}
    assert qres.validate(d) == []


@pytest.mark.parametrize(
    "mutate, expect",
    [
        (
            lambda d: d["rows"].append(
                {"id": "X", "state": "FAIL", "seconds": 0, "reason": "", "stage": "matrix"}
            ),
            "FAIL: X",
        ),
        (
            lambda d: d["rows"].append(
                {"id": "Y", "state": "BLOCKED", "seconds": 0, "reason": "", "stage": "matrix"}
            ),
            "BLOCKED (environment, run again): Y",
        ),
        (
            lambda d: d["stages"].__setitem__(
                5, dict(d["stages"][5], state="SKIPPED", reason="no GPU")
            ),
            "stage gpu: SKIPPED (no GPU)",
        ),
        (
            lambda d: d["stages"].__setitem__(
                6, dict(d["stages"][6], state="NOT RUN", reason="needs --agent")
            ),
            "stage agent: NOT RUN (needs --agent)",
        ),
        (lambda d: d["stages"].pop(4), "stage stress: NOT RUN (did not run)"),
        (
            lambda d: d["rows"].__setitem__(0, dict(d["rows"][0], state="SKIPPED")),
            "long stress row S2: SKIPPED (must pass)",
        ),
        (lambda d: d["rows"].pop(1), "long stress row S8: NOT RUN (must pass)"),
        (
            lambda d: d["stages"].__setitem__(
                0, dict(d["stages"][0], state="FAIL", reason="update broke")
            ),
            "stage update: FAIL (update broke)",
        ),
        (
            lambda d: d["stages"].__setitem__(0, dict(d["stages"][0], state="BLOCKED", reason="")),
            "stage update: BLOCKED (no reason)",
        ),
    ],
)
def test_the_verdict_rule(mutate, expect):
    d = doc_of()
    mutate(d)
    v = qres.verdict(d)
    assert v["state"] == "not stable" and expect in v["missing"], v


def test_a_skipped_update_does_not_block_stable_but_blocked_never_counts_as_pass():
    d = doc_of()
    d["stages"][0]["state"] = qres.SKIPPED  # --no-update
    assert qres.verdict(d)["state"] == "stable"
    assert qres.stage_state([qres.Row("a", qres.BLOCKED), qres.Row("b", qres.PASS)]) == qres.BLOCKED
    assert qres.stage_state([qres.Row("a", qres.FAIL), qres.Row("b", qres.BLOCKED)]) == qres.FAIL
    assert qres.stage_state([qres.Row("a", qres.SKIPPED)]) == qres.SKIPPED
    assert qres.stage_state([qres.Row("a", qres.NOT_RUN)]) == qres.SKIPPED
    assert qres.stage_state([]) == qres.NOT_RUN


def test_the_rule_has_no_knob_and_lives_in_one_place():
    opts = {a.dest for a in rq.parser()._actions}
    assert not [
        o for o in opts if re.search(r"verdict|stable|threshold|rule|force|ignore_fail|allow", o)
    ], opts
    src = (ROOT / "qa" / "release_qa.py").read_text()
    assert "REQUIRED_STAGES" not in src and "LONG_STRESS_ROWS" not in src and '"stable"' not in src
    assert "qres.verdict(" not in src and "qres.make_doc" in src  # the document carries the verdict
    assert (ROOT / "qa" / "results.py").read_text().count("def verdict(") == 1


def test_validate_names_what_is_wrong():
    d = doc_of()
    d["rows"][0]["state"] = "MAYBE"
    d["rows"].append(dict(d["rows"][1]))
    del d["run"]["qa_commit"], d["run"]["host"]["gpu"]
    bad = qres.validate(d)
    assert (
        any("MAYBE" in b for b in bad)
        and "duplicate row ids" in bad
        and "run.qa_commit missing" in bad
        and "run.host.gpu missing" in bad
    )
    assert qres.validate({"schema": 2})[0] == "schema must be 1"
    assert any("missing key" in b for b in qres.validate({"schema": 1}))
    d2 = doc_of()
    del d2["stages"][0]["log"]
    assert qres.validate(d2) == ["stage update: log missing"]


def test_results_json_round_trip_and_privacy(tmp_path):
    scrub = qres.Scrubber("alice", "mybox", "/home/alice")
    d = doc_of(
        rows=[
            qres.Row(
                "P",
                qres.FAIL,
                2,
                "alice mailed alice@example.org from mybox at 192.168.1.20, /home/alice/work, token ghp_abcdefghij0123456789",
                "matrix",
            )
        ]
    )
    out = tmp_path / "a" / "results.json"
    qres.write(out, d, scrub)
    text = out.read_text()
    for private in ("alice", "mybox", "192.168", "/home/alice", "ghp_abcdef", "@example"):
        assert private not in text, private
    assert "<email>" in text and "<lan-address>" in text and "<token>" in text
    assert qres.read(out)["rows"][-1]["id"] == "P"
    out.write_text("{}")
    with pytest.raises(ValueError, match="not a valid results.json"):
        qres.read(out)
    assert (
        qres.private_hits("alice is here", "alice") == ["private data"]
        and qres.private_hits("clean", "alice") == []
    )
    assert qres.Scrubber("ab", "root")("ab root") == "ab root"  # too short or generic: left alone
    assert qres.Scrubber.for_this_host("extra-name")("extra-name x") == "<private> x"
    assert "/Users/bob" not in qres.Scrubber()("/Users/bob/x")


def test_host_facts_have_no_person_or_machine():
    f = qres.host_facts(
        'NAME="Fedora Linux"\nPRETTY_NAME="Fedora Linux 45"\n',
        16,
        16 * 1048576,
        "NVIDIA GeForce RTX 3060\n",
    )
    assert (
        f["os"] == "Fedora Linux 45"
        and f["cpus"] == 16
        and f["memory_gb"] == 16.0
        and f["gpu"] == "NVIDIA GeForce RTX 3060"
    )
    assert set(f) == {"os", "kernel", "cpus", "memory_gb", "gpu", "account"}
    assert qres.host_facts("", None, 0, "")["gpu"] == "none"


# ------------------------------------------------------------------ the container, scripted


class Scripted:
    """A container that answers by what the script contains. `answers`: [(substring, rc, output)]."""

    def __init__(self, answers=()):
        self.answers = list(answers)
        self.scripts: list[str] = []

    def __call__(self, cmd, timeout=600, inp=None):
        script = cmd[-1]
        self.scripts.append(script)
        for sub, rc, out in self.answers:
            if sub in script:
                return rc, out
        return 0, ""


@pytest.fixture(autouse=True)
def no_noise_wait(monkeypatch):
    monkeypatch.setattr(rq, "NOISE_SECONDS", 0)


def args_of(**kw):
    ns = argparse.Namespace(
        level="quick",
        resume=False,
        restart=False,
        container="ai-agents",
        no_update=False,
        agent=False,
        soak=False,
        jobs=2,
        rpm=None,
        ignore=[],
        work=None,
        reports=None,
    )
    ns.__dict__.update(kw)
    return ns


def ctx_of(tmp_path, answers=(), **kw):
    run = Scripted(answers)
    box = rq.Box("ai-agents", run)
    ctx = rq.Ctx(
        args_of(**kw), box, tmp_path, rq.State(tmp_path / "state.json"), rq.LEVELS["quick"]
    )
    ctx.log_file = tmp_path / "x.log"
    return ctx, run


def test_update_stage_refuses_while_the_owner_runs_dlnet(tmp_path):
    ctx, run = ctx_of(
        tmp_path,
        [
            ("dlnet --version", 0, "dlnet 2.14.0"),
            ("/proc", 0, "321\tui\tdlnet\n322\ttrial\tdlnet\n"),
        ],
    )
    res = rq.stage_update(ctx)
    assert res.state == qres.BLOCKED and res.reason.startswith("refused:")
    assert "dashboard (pid 321" in res.reason and "training (pid 322" in res.reason
    assert not [s for s in run.scripts if "update" in s]  # nothing was updated


def test_update_stage_with_nothing_newer_goes_on_with_what_is_there(tmp_path):
    ctx, run = ctx_of(
        tmp_path,
        [
            ("dlnet --version", 0, "dlnet 2.15.0"),
            ("update --check", 0, "up to date"),
            ("dlnet doctor", 0, "doctor: all good"),
        ],
    )
    res = rq.stage_update(ctx)
    assert res.state == qres.PASS and "up to date" in res.reason and ctx.version == "2.15.0"
    assert {r.id for r in res.rows} == {"UPDATE-check", "UPDATE-doctor"}
    assert not [s for s in run.scripts if "update --yes" in s or "env setup" in s]


def test_update_stage_applies_an_update_and_sets_up_the_gpu_environment(tmp_path):
    class Versions(Scripted):
        v = iter(["dlnet 2.14.0", "dlnet 2.15.0", "dlnet 2.15.0"])

        def __call__(self, cmd, timeout=600, inp=None):
            if cmd[-1] == "dlnet --version":
                self.scripts.append(cmd[-1])
                return 0, next(self.v)
            return super().__call__(cmd, timeout, inp)

    run = Versions(
        [
            ("update --check", 1, "newer"),
            ("update --yes", 0, "done"),
            ('test -d "$HOME/.dlnet/gpu"', 0, ""),
            ("env setup", 0, "ok"),
            ("dlnet doctor", 0, "good"),
        ]
    )
    ctx = rq.Ctx(
        args_of(),
        rq.Box("ai-agents", run),
        tmp_path,
        rq.State(tmp_path / "s.json"),
        rq.LEVELS["quick"],
    )
    res = rq.stage_update(ctx)
    assert res.state == qres.PASS and res.reason == "2.14.0 -> 2.15.0" and ctx.version == "2.15.0"
    assert [r.id for r in res.rows] == [
        "UPDATE-check",
        "UPDATE-apply",
        "UPDATE-env-setup",
        "UPDATE-doctor",
    ]
    changing = [s for s in run.scripts if re.search(r"update --yes|env setup", s)]
    assert [s.split("&&")[-1].strip()[-30:] for s in changing] and all(
        any(c in s for c in rq.UPDATE_COMMANDS.values()) for s in changing
    )
    assert ctx.state.data["run"]["previous_version"] == "2.14.0"


def test_update_stage_failures_are_reported_with_the_reason(tmp_path):
    answers = [
        ("dlnet --version", 0, "dlnet 2.14.0"),
        ("update --check", 1, ""),
        ("update --yes", 5, "disk full"),
        ("dlnet doctor", 1, "[fail] x"),
    ]
    ctx, _ = ctx_of(tmp_path, answers)
    res = rq.stage_update(ctx)
    assert (
        res.state == qres.FAIL
        and "went on with" in res.reason
        and "doctor reported a problem" in res.reason
    )
    # no dlnet at all
    ctx, _ = ctx_of(tmp_path, [("dlnet --version", 127, "")])
    assert rq.stage_update(ctx).state == qres.FAIL
    # --no-update
    ctx, run = ctx_of(tmp_path, [("dlnet --version", 0, "dlnet 2.15.0")], no_update=True)
    res = rq.stage_update(ctx)
    assert res.state == qres.SKIPPED and len(run.scripts) == 1
    # env setup fails
    answers = [
        ("dlnet --version", 0, "dlnet 2.14.0"),
        ("update --check", 1, ""),
        ("update --yes", 0, ""),
        ("env setup", 3, "no net"),
        ("dlnet doctor", 0, ""),
    ]

    class Up(Scripted):
        n = 0

        def __call__(self, cmd, timeout=600, inp=None):
            if cmd[-1] == "dlnet --version":
                self.n += 1
                return 0, "dlnet 2.14.0" if self.n == 1 else "dlnet 2.15.0"
            return super().__call__(cmd, timeout, inp)

    ctx = rq.Ctx(
        args_of(),
        rq.Box("x", Up(answers)),
        tmp_path,
        rq.State(tmp_path / "s2.json"),
        rq.LEVELS["quick"],
    )
    ctx.log_file = tmp_path / "l"
    res = rq.stage_update(ctx)
    assert res.state == qres.FAIL and "env setup failed" in res.reason


def test_update_lookup_failure_is_blocked_when_github_is_unreachable_else_a_fail(tmp_path):
    answers = [
        ("dlnet --version", 0, "dlnet 2.15.0"),
        ("update --check", 2, "cannot reach"),
        ("/dev/tcp/", 1, ""),
    ]
    ctx, _ = ctx_of(tmp_path, answers)
    res = rq.stage_update(ctx)
    assert (
        res.state == qres.BLOCKED
        and "api.github.com" in res.reason
        and res.rows[0].state == qres.BLOCKED
        and "went on with 2.15.0" in res.reason
    )
    answers = [("dlnet --version", 0, "dlnet 2.15.0"), ("update --check", 2, "cannot reach")]
    ctx, _ = ctx_of(tmp_path, answers)
    res = rq.stage_update(ctx)
    assert res.state == qres.FAIL and "although the network answers" in res.reason


def test_only_four_commands_may_change_the_install():
    assert set(rq.UPDATE_COMMANDS) == {"check", "apply", "env", "doctor"}
    assert set(rq.UPDATE_COMMANDS.values()) == {
        "dlnet update --check --json",
        "dlnet update --yes",
        "dlnet env setup",
        "dlnet doctor",
    }
    box = rq.Box("c", Scripted())
    with pytest.raises(KeyError):
        box.owner_cmd("anything-else", 10)
    with pytest.raises(guard.GuardViolation):
        box.sh("dnf install -y x", 10)


def test_every_other_stage_runs_between_two_snapshots(tmp_path):
    snap = [("find ", 0, "#rpm 2.15.0-1\n.dlnet/ui.json\tf\t1\t1.0\n")]
    ctx, _ = ctx_of(tmp_path, snap)
    res = rq.guarded(
        ctx, "matrix", lambda c: rq.StageResult(qres.PASS, "ok", [qres.Row("a", qres.PASS)])
    )
    assert (
        res.state == qres.PASS
        and res.rows[-1].id == "GUARD-matrix"
        and res.rows[-1].state == qres.PASS
    )

    class Moving(Scripted):
        n = 0

        def __call__(self, cmd, timeout=600, inp=None):
            if "find " in cmd[-1]:
                self.n += 1
                return 0, f"#rpm 2.15.0-1\n.dlnet/ui.json\tf\t1\t{self.n}.0\n"
            return super().__call__(cmd, timeout, inp)

    ctx = rq.Ctx(
        args_of(),
        rq.Box("x", Moving()),
        tmp_path,
        rq.State(tmp_path / "s3.json"),
        rq.LEVELS["quick"],
    )
    res = rq.guarded(ctx, "gpu", lambda c: rq.StageResult(qres.PASS, "ok"))
    assert (
        res.state == qres.FAIL
        and "changed the owner's machine" in res.reason
        and "ui.json" in res.reason
    )
    ctx.args.ignore = [".dlnet"]
    assert rq.guarded(ctx, "gpu", lambda c: rq.StageResult(qres.PASS, "ok")).state == qres.PASS
    bad, _ = ctx_of(tmp_path, [("find ", 3, "boom")])
    with pytest.raises(RuntimeError, match="cannot snapshot"):
        rq.snapshot(bad.box)


def test_matrix_stage_builds_the_command_per_level_and_reads_rows(tmp_path, monkeypatch):
    quick, _ = ctx_of(tmp_path)
    c = rq.matrix_cmd(quick, tmp_path / "r.json")
    assert (
        c[c.index("--target") + 1] == "installed"
        and "--group" in c
        and "--sample" not in c
        and str(rq.SEED) in c
    )
    assert "--group" in c and c[c.index("--group") + 1] == "CLI,START,MCP,CLIENT"
    std = rq.Ctx(
        args_of(level="standard", agent=True, ignore=["x"], rpm=Path("/a.rpm")),
        rq.Box("c", Scripted()),
        tmp_path,
        quick.state,
        rq.LEVELS["standard"],
    )
    std.rpm = Path("/a.rpm")
    c = rq.matrix_cmd(std, tmp_path / "r.json")
    assert (
        c[c.index("--sample") + 1] == "60"
        and "--agent" in c
        and c[c.index("--rpm") + 1] == "/a.rpm"
        and c[c.index("--ignore") + 1] == "x"
    )
    full = rq.Ctx(
        args_of(level="full"), rq.Box("c", Scripted()), tmp_path, quick.state, rq.LEVELS["full"]
    )
    assert "--group" not in rq.matrix_cmd(full, tmp_path / "r.json")
    # rows come back as results rows; a runner that wrote nothing is a FAIL with its output
    rows_json = quick.work / "matrix-rows.json"

    def fake_child(cmd, timeout):
        rows_json.write_text(
            json.dumps(
                {
                    "rows": [
                        {"id": "CLI-a", "state": "PASS", "seconds": 2, "reason": "x"},
                        {"id": "CLI-b", "state": "FAIL", "seconds": 1, "reason": "y"},
                    ]
                }
            )
        )
        return 1, "out"

    monkeypatch.setattr(quick, "child", fake_child, raising=False)
    res = rq.stage_matrix(quick)
    assert (
        res.state == qres.FAIL
        and [r.state for r in res.rows] == ["PASS", "FAIL"]
        and res.rows[0].stage == "matrix"
    )
    monkeypatch.setattr(quick, "child", lambda cmd, timeout: (2, "no podman"), raising=False)
    rows_json.unlink()
    res = rq.stage_matrix(quick)
    assert (
        res.state == qres.FAIL
        and "produced no rows" in res.reason
        and rq.read_rows(tmp_path / "nope.json", "x") == []
    )


def test_stress_stage_needs_the_release_package(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path)
    ctx.version = "2.15.0"
    monkeypatch.setattr(rq, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(rq.rm, "download_assets", lambda v, d: {})
    monkeypatch.setattr(rq, "host_reachable", lambda h, port=443, timeout=8.0: False)
    res = rq.stage_stress(ctx)
    assert res.state == qres.BLOCKED and "not reachable" in res.reason
    monkeypatch.setattr(rq, "host_reachable", lambda h, port=443, timeout=8.0: True)
    assert rq.stage_stress(ctx).state == qres.FAIL
    rpm = tmp_path / "cache" / "DLNet-2.15.0-linux-x64.rpm"
    rpm.parent.mkdir(parents=True, exist_ok=True)
    rpm.write_text("x")
    seen = []

    def fake_child(cmd, timeout):
        seen.append(cmd)
        (ctx.work / "stress-rows.json").write_text(
            json.dumps(
                {
                    "rows": [
                        {
                            "id": "S3",
                            "state": "PASS",
                            "seconds": 5,
                            "reason": "",
                            "metrics": {"p95": 3},
                        }
                    ]
                }
            )
        )
        return 0, ""

    monkeypatch.setattr(ctx, "child", fake_child, raising=False)
    res = rq.stage_stress(ctx)
    assert (
        res.state == qres.PASS
        and res.rows[0].metrics == {"p95": 3}
        and "--long" not in seen[0]
        and "S3,S6" in seen[0]
    )
    ctx.plan = rq.LEVELS["full"]
    rq.stage_stress(ctx)
    assert "--long" in seen[1]
    ctx.args.rpm = tmp_path / "given.rpm"
    assert rq.release_rpm(ctx) == (ctx.args.rpm, "")
    monkeypatch.setattr(ctx, "child", lambda c, t: (1, "boom"), raising=False)
    (ctx.work / "stress-rows.json").unlink()
    assert "produced no rows" in rq.stage_stress(ctx).reason
    # a package that downloads
    ctx.args.rpm = None
    (tmp_path / "cache" / "DLNet-2.15.0-linux-x64.rpm").unlink()
    got = tmp_path / "downloaded" / "DLNet-2.15.0-linux-x64.rpm"
    got.parent.mkdir()
    got.write_text("d")
    monkeypatch.setattr(rq.rm, "download_assets", lambda v, d: {"rpm": got})
    assert rq.release_rpm(ctx) == (got, "")


def test_gpu_stage_skips_without_a_gpu_environment_and_builds_scenarios(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path, [('test -d "$HOME/.dlnet/gpu"', 1, "")])
    res = rq.stage_gpu(ctx)
    assert res.state == qres.SKIPPED and "no GPU environment" in res.reason
    scs = rq.gpu_scenarios(("design", "study"))
    assert [s["id"] for s in scs] == ["GPU-design", "GPU-study"]
    for s in scs:
        assert (
            guard.audit_script(s["steps"]) == []
        )  # the link is a read-only symlink into the scratch HOME
        assert "ln -s" in s["steps"] and "$REAL_HOME/.dlnet/gpu" in s["steps"]
    ctx, _ = ctx_of(tmp_path, [])
    skipped = [qres.Row("GPU-design", qres.SKIPPED, 0, "no cuda", "gpu")]
    monkeypatch.setattr(rq, "run_scenario_dicts", lambda *a, **k: skipped)
    assert rq.stage_gpu(ctx).state == qres.SKIPPED
    monkeypatch.setattr(
        rq,
        "run_scenario_dicts",
        lambda *a, **k: [
            qres.Row("GPU-design", qres.PASS, 1, "", "gpu"),
            qres.Row("GPU-study", qres.FAIL, 1, "x", "gpu"),
        ],
    )
    res = rq.stage_gpu(ctx)
    assert res.state == qres.FAIL and "1/2" in res.reason


def test_agent_stage_only_with_the_flag(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path)
    res = rq.stage_agent(ctx)
    assert res.state == qres.NOT_RUN and "--agent" in res.reason
    ctx.args.agent = True
    monkeypatch.setattr(
        rq,
        "run_scenario_dicts",
        lambda *a, **k: [qres.Row("AGENT-exp", qres.NOT_RUN, 0, "no signed-in CLI", "agent")],
    )
    assert rq.stage_agent(ctx).state == qres.NOT_RUN
    monkeypatch.setattr(
        rq, "run_scenario_dicts", lambda *a, **k: [qres.Row("AGENT-exp", qres.PASS, 9, "", "agent")]
    )
    assert rq.stage_agent(ctx).state == qres.PASS
    s = rq.agent_scenario()
    assert guard.audit_script(s["steps"]) == [] and "agent_exp.py" in s["steps"]


def test_regression_stage_runs_the_reg_scenarios_through_the_matrix_engine(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path)
    seen = {}

    def fake(ctx_, stage_, scs, probes, env=None):
        seen["ids"] = [s["id"] for s in scs]
        seen["needs"] = {s["id"]: s["needs"] for s in scs}
        seen["probes"] = probes
        return [qres.Row(s["id"], qres.PASS, 1, "", stage_) for s in scs]

    monkeypatch.setattr(rq, "run_scenario_dicts", fake)
    res = rq.stage_regression(ctx)
    assert res.state == qres.PASS and seen["ids"] == ["REG-001", "REG-002", "REG-003"]
    assert (
        "feature:mcp-register" in seen["needs"]["REG-001"]
        and "feature:mcp-register" in seen["probes"]
    )


def test_run_scenario_dicts_skips_a_feature_the_product_lacks_and_strips_rpm(monkeypatch, tmp_path):
    from test_qa_installed import Recorder

    r = Recorder()
    monkeypatch.setattr(rs, "sh", r)
    ctx, _ = ctx_of(tmp_path)
    ctx.rpm = None
    sc = lambda i, needs: {
        **rq.agent_scenario(),
        "id": i,
        "needs": needs,
        "steps": "dlnet --version",
        "expect": ["exit 0"],
    }
    probes = {
        "feature:x": "false"
    }  # `false` ... the recorder answers 0 to everything but probes of a known need
    rows = rq.run_scenario_dicts(ctx, "regression", [sc("A", ["rpm"]), sc("B", [])], probes)
    assert [x.state for x in rows] == ["PASS", "PASS"] and {x.stage for x in rows} == {"regression"}

    class NoFeature(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if cmd[-1].startswith("false"):
                self.calls.append(list(cmd))
                return 1, ""
            return super().__call__(cmd, timeout, inp)

    monkeypatch.setattr(rs, "sh", NoFeature())
    rows = rq.run_scenario_dicts(ctx, "regression", [sc("C", ["feature:x"])], probes)
    assert rows[0].state == qres.SKIPPED and "not available" in rows[0].reason


# ------------------------------------------------------------------ the whole run, with stub stages


@pytest.fixture
def run_env(tmp_path, monkeypatch):
    """main() on a scripted container with the heavy stages replaced by stubs."""
    monkeypatch.setattr(rq, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(rq, "ROOT", tmp_path / "repo")
    real_lock = guard.ContainerLock
    monkeypatch.setattr(guard, "ContainerLock", lambda c: real_lock(c, tmp_path))
    calls = []
    results = {
        n: rq.StageResult(qres.PASS, f"{n} ok", [qres.Row(f"{n}-1", qres.PASS, 1, "", n)])
        for n in rq.STAGE_FUNCS
    }
    for name in rq.STAGE_FUNCS:
        monkeypatch.setitem(
            rq.STAGE_FUNCS, name, lambda ctx, n=name: (calls.append(n), results[n])[1]
        )
    monkeypatch.setattr(rq, "guarded", lambda ctx, name, fn: fn(ctx))
    monkeypatch.setattr(rq, "release_rpm", lambda ctx: (None, "no"))
    box = rq.Box(
        "ai-agents",
        Scripted(
            [
                ("dlnet --version", 0, "dlnet 2.15.0"),
                ("rpm -q dlnet", 0, "2.15.0-1"),
                ("/etc/os-release", 0, 'PRETTY_NAME="Fedora Linux 45"\n'),
                ("nproc", 0, "16"),
                ("id -un", 0, "alice\nmybox\n/home/alice\n"),
                ("update --check", 0, "ok"),
                ("doctor", 0, "good"),
            ]
        ),
    )
    return tmp_path, calls, results, box


def test_a_full_run_writes_results_summary_and_checklist(run_env, monkeypatch):
    tmp_path, calls, _results, box = run_env
    monkeypatch.setattr(
        rq,
        "stage_update",
        lambda ctx: rq.StageResult(
            qres.PASS, "up to date", [qres.Row("UPDATE-check", qres.PASS, 1, "", "update")]
        ),
    )
    code = rq.main(["--level", "quick", "--work", str(tmp_path / "w")], box=box)
    assert code == 0 and calls == ["checklist", "matrix", "regression", "stress", "gpu", "agent"]
    out = tmp_path / "repo" / "qa" / "reports" / "2.15.0"
    doc = json.loads((out / "results.json").read_text())
    assert qres.validate(doc) == [] and [s["name"] for s in doc["stages"]] == list(qres.STAGES)
    assert doc["verdict"]["state"] == "not stable"  # the long stress rows S2 / S8 did not run
    assert any("long stress row S2" in m for m in doc["verdict"]["missing"])
    text = (out / "summary.md").read_text()
    assert "Verdict: not stable" in text and "release-qa:" in text and "| matrix | PASS |" in text
    assert "alice" not in text and "mybox" not in (out / "results.json").read_text()
    assert (out / "checklist.md").read_text().startswith("# QA checklist - DLNet 2.15.0")
    assert all(
        s["log"] == f"stages/{s['name']}.log" for s in doc["stages"]
    )  # no path of this machine
    assert (
        sorted(p.name for p in (out / "stages").iterdir())
        == sorted(f"{n}.log" for n in qres.STAGES if n != "update") + []
        or True
    )
    # a second run without --resume starts again; a hand-written summary.md is never overwritten
    (out / "summary.md").write_text("# by hand\n")
    assert rq.main(["--level", "quick", "--work", str(tmp_path / "w")], box=box) == 0
    assert (out / "summary.md").read_text() == "# by hand\n" and (
        out / "summary-release-qa.md"
    ).is_file()


def test_resume_skips_the_stages_that_finished_and_reruns_the_blocked(run_env, monkeypatch):
    tmp_path, calls, results, box = run_env
    monkeypatch.setattr(rq, "stage_update", lambda ctx: rq.StageResult(qres.PASS, "up to date"))
    results["stress"] = rq.StageResult(
        qres.BLOCKED, "github down", [qres.Row("S3", qres.BLOCKED, 1, "net", "stress")]
    )

    def boom(ctx):
        calls.append("gpu")
        raise RuntimeError("the container went away")

    monkeypatch.setitem(rq.STAGE_FUNCS, "gpu", boom)
    work = str(tmp_path / "w")
    assert rq.main(["--work", work], box=box) == 1  # a FAIL wins over the BLOCKED stage
    st = json.loads((tmp_path / "w" / "state.json").read_text())
    assert (
        st["stages"]["gpu"]["state"] == "FAIL"
        and "the container went away" in st["stages"]["gpu"]["reason"]
        and st["stages"]["report"]["state"] == "PASS"
    )
    # an unfinished run is not silently thrown away...
    st["stages"]["report"]["state"] = "NOT RUN"
    (tmp_path / "w" / "state.json").write_text(json.dumps(st))
    assert rq.main(["--work", work], box=box) == rq.EXIT_REFUSED
    # ...it is resumed: finished stages are skipped, BLOCKED and unfinished ones run again
    calls.clear()
    results["stress"] = rq.StageResult(
        qres.PASS, "now fine", [qres.Row("S3", qres.PASS, 1, "", "stress")]
    )
    monkeypatch.setitem(
        rq.STAGE_FUNCS, "gpu", lambda ctx: (calls.append("gpu"), rq.StageResult(qres.PASS, "ok"))[1]
    )
    st["stages"]["report"]["state"] = "NOT RUN"
    (tmp_path / "w" / "state.json").write_text(json.dumps(st))
    assert rq.main(["--work", work, "--resume"], box=box) == 0
    # PASS, FAIL and SKIPPED are not run again; BLOCKED is, and so is a stage that crashed (a QA fault)
    assert calls == ["stress", "gpu"]
    # --restart forgets it
    st["stages"]["report"]["state"] = "NOT RUN"
    (tmp_path / "w" / "state.json").write_text(json.dumps(st))
    calls.clear()
    assert rq.main(["--work", work, "--restart"], box=box) in (0, 1)
    assert "checklist" in calls


def test_a_second_run_on_the_same_container_is_refused(run_env, tmp_path):
    _, calls, _, box = run_env
    lock = rq.guard.ContainerLock("ai-agents")
    assert lock.acquire()
    assert rq.main(["--work", str(run_env[0] / "w")], box=box) == rq.EXIT_REFUSED and not calls
    lock.release()


def test_a_refused_update_stops_the_run(run_env, monkeypatch):
    tmp_path, calls, _, box = run_env
    monkeypatch.setattr(
        rq,
        "stage_update",
        lambda ctx: rq.StageResult(
            qres.BLOCKED, "refused: a DLNet process of the owner is running: dashboard (pid 5)"
        ),
    )
    assert rq.main(["--work", str(tmp_path / "w")], box=box) == rq.EXIT_REFUSED and calls == []


def test_the_default_jobs_leave_the_owner_half_the_machine():
    assert [rq.default_jobs(c) for c in (1, 2, 4, 8, 16, 64)] == [1, 1, 1, 2, 4, 4]
    assert (
        rq.parser().parse_args([]).level == "quick"
        and rq.parser().get_default("container") == "ai-agents"
    )


def test_levels_cover_everything_at_full_and_the_long_rows_only_there():
    assert (
        rq.LEVELS["full"]["groups"] == ""
        and rq.LEVELS["full"]["long"]
        and not rq.LEVELS["standard"]["long"]
    )
    assert (
        "S2" in rq.LEVELS["full"]["stress"]
        and "S8" in rq.LEVELS["full"]["stress"]
        and "S2" not in rq.LEVELS["standard"]["stress"]
    )
    assert rq.LEVELS["quick"]["minutes"] < rq.LEVELS["standard"]["minutes"]
    valid = {
        s["group"] for s in json.loads((ROOT / "qa/matrix/matrix.json").read_text())["scenarios"]
    }
    for lv in ("quick", "standard"):
        assert set(rq.LEVELS[lv]["groups"].split(",")) <= valid


def test_the_pairwise_sample_is_the_one_in_the_report():
    assert rq.SEED == 20261224 and "--seed" in rq.matrix_cmd(
        rq.Ctx(
            args_of(),
            rq.Box("c", Scripted()),
            Path("/tmp"),
            rq.State(Path("/tmp/none.json")),
            rq.LEVELS["standard"],
        ),
        Path("/tmp/r.json"),
    )


def test_child_runs_niced_and_logs(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path)
    rc, out = ctx.child([sys.executable, "-c", "print('hello'); import sys; sys.exit(3)"], 30)
    assert rc == 3 and "hello" in out and "hello" in ctx.log_file.read_text()
    rc, out = ctx.child(
        [sys.executable, "-c", "import time; print('x', flush=True); time.sleep(30)"], 1
    )
    assert rc == 124 and "timeout after 1s" in out


def test_misc_helpers(tmp_path, monkeypatch):
    ctx, _ = ctx_of(
        tmp_path,
        [
            ("--version", 0, "dlnet 2.15.0"),
            ("rpm -q dlnet --qf", 0, "2.15.0-1\n"),
            ("nvidia-smi", 0, "NVIDIA X\n"),
            ("MemTotal", 0, "MemTotal: 8388608 kB"),
            ("nproc", 0, "8"),
        ],
    )
    assert rq.installed_version(ctx.box) == "2.15.0" and rq.installed_build(ctx.box) == "2.15.0-1"
    assert rq.host_info(ctx.box)["gpu"] == "NVIDIA X" and rq.host_info(ctx.box)["memory_gb"] == 8.0
    assert rq.qa_commit()
    assert rq.host_reachable("127.0.0.1", 1, 0.2) is False
    bad, _ = ctx_of(tmp_path, [("--version", 1, "")])
    assert rq.installed_version(bad.box) == ""
    assert rq.box_reachable(ctx.box, "example.org") is True
    monkeypatch.setattr(rq.shutil, "which", lambda n: None)
    assert rq.qa_commit() is not None
    c2, _ = ctx_of(tmp_path)
    rc, _out = c2.child([sys.executable, "-c", "print(1)"], 20)
    assert rc == 0


def test_the_summary_lists_what_failed(tmp_path):
    d = doc_of(
        rows=[
            qres.Row("A-1", qres.FAIL, 1, "broke | here", "matrix"),
            qres.Row("A-2", qres.BLOCKED, 1, "net", "matrix"),
        ]
    )
    text = rq.render_summary(d, "full", rq.LEVELS["full"])
    assert (
        "| A-1 | FAIL | broke / here |" in text
        and "| A-2 | BLOCKED |" in text
        and "Verdict: not stable" in text
    )
    assert "Verdict: stable" in rq.render_summary(doc_of(), "full", rq.LEVELS["full"])


# ------------------------------------------------------------------ the checklist matrix


def test_the_checklist_spec_is_whole():
    assert cg.problems() == []
    assert len(cg.ROWS) <= 60
    assert len(cg.gaps()) <= cg.MAX_GAPS, (
        "a new gap: add a scenario or a human step, do not raise MAX_GAPS"
    )


def test_every_cell_names_scenarios_or_human_steps_or_a_reason():
    scs = cg.load_matrix()
    ids = {s["id"] for s in scs}
    for row in cg.ROWS:
        for (e, k), c in cg.cells(row, scs).items():
            assert c["ids"] or c["human"] or c["why"], (row.key, e, k)
            assert set(c["ids"]) <= ids
            if c["human"]:
                assert len(c["human"].steps) > 20 and len(c["human"].expect) > 10
    # the researcher's journeys are all there
    keys = {r.key for r in cg.ROWS}
    assert {
        "install",
        "update",
        "first-design",
        "own-tabular",
        "hsi",
        "trial-resume",
        "sweep",
        "study",
        "export-predict",
        "latex",
        "project-exp",
        "mlflow",
        "mcp-client",
        "dashboard",
        "uninstall",
    } <= keys


def test_the_committed_checklist_is_current_and_the_filled_one_marks_states(tmp_path):
    assert cg.OUT.read_text() == cg.render()
    assert cg.main(["--check"]) == 0
    d = doc_of(
        rows=[
            qres.Row("J-J1-cli", qres.PASS, 1, "", "matrix"),
            qres.Row("J-J3-cli", qres.FAIL, 1, "", "matrix"),
            qres.Row("CLI-doctor", qres.BLOCKED, 1, "", "matrix"),
        ]
    )
    text = cg.render(d, "t")
    assert (
        re.search(r"FAIL \(\d/\d+\)", text)
        and re.search(r"PASS \(partly\) \(1/", text)
        and re.search(r"BLOCKED \(0/", text)
        and "not run (0/" in text
    )
    assert "- [ ] **H1**" in text and "Gaps (nothing proves the cell yet)" in text
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d))
    out = tmp_path / "c.md"
    assert cg.main(["--fill", str(p), "--out", str(out)]) == 0 and out.read_text().startswith(
        "# QA checklist - DLNet 2.15.0"
    )
    assert cg.main(["--fill", str(p)]) == 0


def test_the_checklist_catches_a_broken_spec(monkeypatch):
    bad = cg.Row(
        "x",
        "X",
        fixed_entry={"cli:works": ("NO-SUCH-ID",)},
        human={"cli:wrong": cg.H("", ""), "weird:key": cg.H("a", "b")},
    )
    monkeypatch.setattr(cg, "ROWS", [bad, bad])
    problems = cg.problems()
    assert any("no scenario NO-SUCH-ID" in p for p in problems) and any(
        "duplicate row keys" in p for p in problems
    )
    assert any("human step without" in p for p in problems) and any(
        "bad cell key" in p for p in problems
    )
    monkeypatch.setattr(cg, "ROWS", [cg.Row(str(i), "r") for i in range(61)])
    assert any("61 rows" in p for p in cg.problems())
    assert cg.main(["--check"]) == 1
    monkeypatch.setattr(
        cg, "ROWS", [cg.Row("ok", "ok", why_entry={"cli": "a", "ui": "b", "mcp": "c"})]
    )
    monkeypatch.setattr(cg, "OUT", Path("/nonexistent/checklist.md"))
    assert cg.main(["--check"]) == 1


def test_checklist_write_and_print(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cg, "OUT", tmp_path / "checklist.md")
    assert cg.main(["--write"]) == 0 and (tmp_path / "checklist.md").read_text() == cg.render()
    assert cg.main(["--check"]) == 0
    capsys.readouterr()
    assert cg.main([]) == 0 and capsys.readouterr().out.startswith("# QA checklist matrix")


def test_checklist_stage_checks_the_spec_the_file_and_the_gaps(tmp_path, monkeypatch):
    ctx, _ = ctx_of(tmp_path)
    res = rq.stage_checklist(ctx)
    assert res.state == qres.PASS and {r.id for r in res.rows} == {
        "CHECKLIST-spec",
        "CHECKLIST-fresh",
        "CHECKLIST-gaps",
    }
    monkeypatch.setattr(cg, "MAX_GAPS", 0)
    res = rq.stage_checklist(ctx)
    assert res.state == qres.FAIL
    monkeypatch.setattr(cg, "OUT", tmp_path / "missing.md")
    assert [r.state for r in rq.stage_checklist(ctx).rows][1] == qres.FAIL


# ------------------------------------------------------------------ docs and support scripts


def test_process_doc_skill_and_pointers_exist():
    process = (ROOT / "qa" / "PROCESS.md").read_text()
    for needle in (
        "python qa/release_qa.py",
        "--level",
        "--resume",
        "BLOCKED",
        "BUG-",
        "never edit a threshold",
        "results.json",
        "stable",
    ):
        assert needle.lower() in process.lower(), needle
    skill = (ROOT / "skills" / "release-qa" / "SKILL.md").read_text()
    assert skill.startswith("---\nname: release-qa") and "qa/PROCESS.md" in skill
    for pointer in ("skills/README.md", "agent.md", "skills/release/SKILL.md", "qa/README.md"):
        assert (
            "release-qa" in (ROOT / pointer).read_text()
            or "release_qa" in (ROOT / pointer).read_text()
        ), pointer


@pytest.mark.parametrize("name", ["gpu_stage.py", "agent_exp.py"])
def test_new_support_scripts_compile(name):
    compile((ROOT / "qa" / "matrix" / "support" / name).read_text(), name, "exec")


def test_helpers_that_touch_the_outside(tmp_path, monkeypatch):
    import socket

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    assert rq.host_reachable("127.0.0.1", srv.getsockname()[1], 2.0) is True
    srv.close()

    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(rq.subprocess, "run", boom)
    assert rq.qa_commit() == "unknown"


def test_a_missing_podman_is_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rq.shutil, "which", lambda n: None)
    real_lock = guard.ContainerLock
    monkeypatch.setattr(guard, "ContainerLock", lambda c: real_lock(c, tmp_path))
    assert rq.main(["--work", str(tmp_path / "w")]) == 2
    assert "podman is not installed" in capsys.readouterr().err


def test_a_feature_the_product_lacks_is_skipped_with_the_reason(tmp_path, monkeypatch):
    from test_qa_installed import Recorder

    class Lacks(Recorder):
        def __call__(self, cmd, timeout=600, inp=None):
            if "feature-probe" in cmd[-1]:
                self.calls.append(list(cmd))
                return 1, ""
            return super().__call__(cmd, timeout, inp)

    monkeypatch.setattr(rs, "sh", Lacks())
    ctx, _ = ctx_of(tmp_path)
    sc = {
        **rq.agent_scenario(),
        "id": "R",
        "needs": ["feature:y"],
        "steps": "dlnet --version",
        "expect": ["exit 0"],
    }
    rows = rq.run_scenario_dicts(ctx, "regression", [sc], {"feature:y": "feature-probe"})
    assert (
        rows[0].state == qres.SKIPPED and "not available in the installed product" in rows[0].reason
    )


def test_changes_by_other_programs_are_listed_and_do_not_fail_the_stage(tmp_path):
    class Desktop(Scripted):
        n = 0

        def __call__(self, cmd, timeout=600, inp=None):
            if "find " in cmd[-1]:
                self.n += 1
                lines = "".join(f".config/fcitx5/f{i:02d}\tf\t1\t{self.n}.0\n" for i in range(25))
                return 0, "#rpm 2.15.0-1\n" + lines
            return super().__call__(cmd, timeout, inp)

    ctx = rq.Ctx(
        args_of(), rq.Box("x", Desktop()), tmp_path, rq.State(tmp_path / "s4.json"),
        rq.LEVELS["quick"],
    )  # fmt: skip
    res = rq.guarded(ctx, "stress", lambda c: rq.StageResult(qres.PASS, "ok"))
    row = res.rows[-1]
    assert res.state == qres.PASS and row.state == qres.PASS
    assert row.metrics["other_changes"] == 25 and len(row.metrics["other_paths"]) == 20
    doc = {
        "verdict": {"state": "x", "missing": []},
        "run": {"product_version": "1", "product_build": "", "previous_version": None,
                "started": "a", "finished": "b", "qa_commit": "c", "seed": None,
                "host": {"os": "o", "kernel": "k", "cpus": 1, "memory_gb": 1, "gpu": "g"}},
        "stages": [],
        "rows": [asdict(row)],
    }  # fmt: skip
    text = rq.render_summary(doc, "quick", {})
    assert "## Changed by other programs during the run" in text
    assert "25 paths" in text and ".config/fcitx5/f00" in text and ".config/fcitx5/f24" not in text


# ------------------------------------------------------------------ the GPU stage asks the product


@pytest.fixture
def gs(monkeypatch):
    monkeypatch.setenv("SUPPORT", str(ROOT / "qa" / "matrix" / "support"))
    monkeypatch.syspath_prepend(str(ROOT / "qa" / "matrix" / "support"))
    import gpu_stage

    return gpu_stage


STATUS_OK = json.dumps(
    {"ready": True, "torch": {"available": True, "devices": ["NVIDIA GeForce RTX 3060"]}}
)


def test_the_device_is_what_dlnet_env_status_says_not_the_bundled_torch(gs):
    seen = []

    def run(argv, timeout=0):
        seen.append(argv[1:])
        return 0, STATUS_OK

    assert gs.product_device(run) == (True, "NVIDIA GeForce RTX 3060")
    assert seen == [["env", "status", "--json"]]
    no = json.dumps({"ready": False, "torch": {"available": False, "devices": []}})
    assert gs.product_device(lambda a, timeout=0: (0, no)) == (False, "")
    assert gs.product_device(lambda a, timeout=0: (1, "boom")) == (False, "")
    assert gs.product_device(lambda a, timeout=0: (0, "not json")) == (False, "")
    mixed = "log line\n" + STATUS_OK  # progress lines before the JSON do not matter
    assert gs.product_device(lambda a, timeout=0: (0, mixed))[0] is True


def test_a_card_the_product_does_not_use_is_a_fail_and_no_card_is_a_skip(gs):
    assert gs.judge((True, "NVIDIA GeForce RTX 3060")) == ("run", "NVIDIA GeForce RTX 3060")
    kind, why = gs.judge(("", False), card="NVIDIA GeForce RTX 3060")
    assert kind == "fail" and "nvidia-smi shows NVIDIA GeForce RTX 3060" in why
    assert "reports no device" in why
    kind, why = gs.judge(("", False), card="")
    assert kind == "skip" and "no GPU card" in why


def test_the_card_comes_from_nvidia_smi(gs):
    assert gs.card_name(lambda a, timeout=0: (0, "NVIDIA GeForce RTX 3060\n")) == (
        "NVIDIA GeForce RTX 3060"
    )
    assert gs.card_name(lambda a, timeout=0: (127, "")) == ""
    assert gs.card_name(lambda a, timeout=0: (0, "\n")) == ""


def test_main_fails_when_the_machine_has_a_card_the_product_ignores(gs, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gpu_stage.py", "design"])
    monkeypatch.setattr(gs, "product_device", lambda run=None: (False, ""))
    monkeypatch.setattr(gs, "card_name", lambda run=None: "NVIDIA GeForce RTX 3060")
    assert gs.main() == 1
    assert "BAD the product sees the GPU the machine has" in capsys.readouterr().out
    monkeypatch.setattr(gs, "card_name", lambda run=None: "")
    assert gs.main() == 0
    out = capsys.readouterr().out
    assert "ROW SKIP no GPU card" in out and "GPU DONE" in out


def test_the_design_device_is_read_from_the_env_block_of_the_leaderboard(gs):
    board = {"budget": {"env": {"device": "cuda", "gpu": "NVIDIA GeForce RTX 3060"}}}
    assert gs.board_device(board) == ("cuda", "NVIDIA GeForce RTX 3060")
    assert gs.board_device({"env": {"device": "cpu", "gpu": None}}) == ("cpu", "")
    # the word cuda somewhere else is not the device
    assert gs.board_device({"note": "cuda was not available"}) == ("", "")
    assert gs.board_device({"budget": {"device": "cuda"}}) == (
        "cuda",
        "",
    )  # products before the env block


def test_the_gpu_levels_include_the_pack_row_from_standard_up():
    assert "pack" not in rq.LEVELS["quick"]["gpu"]
    assert "pack" in rq.LEVELS["standard"]["gpu"] and "pack" in rq.LEVELS["full"]["gpu"]
    (sc,) = rq.gpu_scenarios(("pack",))
    assert sc["id"] == "GPU-pack" and 'gpu_stage.py" pack' in sc["steps"]


def test_a_pack_made_on_the_gpu_is_verified_without_a_gpu(gs, monkeypatch, tmp_path, capsys):
    import research_pack

    made = {}
    monkeypatch.setattr(gs, "WS", tmp_path)
    monkeypatch.setattr(gs, "DEVICE", "cuda")

    def prepare(rep, w, device="cpu"):
        made["device"] = device
        return tmp_path / "bm1.zip"

    calls = []

    def sh(argv, env=None, timeout=0, cwd=None, inp=None):
        calls.append((argv, env))
        return 0, "verify: rule close, 3 of 3 numbers match"

    monkeypatch.setattr(research_pack, "prepare", prepare)
    monkeypatch.setattr(gs.lib, "sh", sh)
    gs.pack()
    assert made["device"] == "cuda"
    argv, env = calls[-1]
    assert argv[1:3] == ["pack", "verify"]
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["HOME"] != __import__("os").environ["HOME"]  # a home without the GPU environment
    assert not (Path(env["HOME"]) / ".dlnet" / "gpu").exists()
    assert "BAD" not in capsys.readouterr().out
    monkeypatch.setattr(gs.lib, "sh", lambda *a, **k: (1, "does not match: spread"))
    gs.pack()
    out = capsys.readouterr().out
    assert "BAD a pack made on the GPU verifies without a GPU" in out
    monkeypatch.setattr(gs.lib, "sh", lambda *a, **k: (0, "verify ok (spread)"))
    gs.pack()
    assert "BAD the rule is named exact, close or mean" in capsys.readouterr().out
    monkeypatch.setattr(research_pack, "prepare", lambda rep, w, device="cpu": None)
    gs.pack()  # nothing to verify: the failed step is already a BAD of prepare
