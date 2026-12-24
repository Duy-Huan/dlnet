"""Generated flows (qa/matrix/flows.py, support/flow_run.py): coverage proof, the command rule, the runner."""

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "qa" / "matrix"), str(ROOT / "qa" / "matrix" / "support")]

import flow_run
import flows

from dlnet import cli


def test_flows_cover_every_ordered_pair_and_every_entry_switch():
    fl = flows.generate()
    assert flows.problems(fl) == []
    cov = flows.coverage(fl)
    assert cov["pairs_missing"] == [] and cov["pairs"] == 63
    assert 4 <= min(len(f["steps"]) for f in fl) and max(len(f["steps"]) for f in fl) <= 7
    assert flows.generate() == fl and flows.generate(7) != fl  # deterministic, seeded
    assert sum(1 for f in fl if f["fault"]) >= 4


def test_the_coverage_check_sees_a_missing_pair_a_bad_entry_and_a_bad_length():
    fl = flows.generate()
    broken = [dict(f) for f in fl[1:]]
    assert any("without a flow" in p for p in flows.problems(broken[:2]))
    bad = json.loads(json.dumps(fl))
    bad[0]["steps"][0] = {"op": "explain", "entry": "cli"}
    assert any("cannot run through" in p for p in flows.problems(bad))
    bad = json.loads(json.dumps(fl))
    bad[0]["steps"] = bad[0]["steps"][:2]
    assert any("2 steps" in p for p in flows.problems(bad))
    bad = json.loads(json.dumps(fl))
    bad[0]["steps"] = [{"op": "design", "entry": "cli"}] * 4
    assert any("repeats" in p for p in flows.problems(bad))
    one_entry = [{"id": "X", "fault": None, "steps": [{"op": "plan", "entry": "cli"}] * 4}]
    assert any("entry switch" in p for p in flows.problems(one_entry))
    assert any("faults never" in p for p in flows.problems(one_entry))


def parser_commands():
    p = cli.build_parser()
    import argparse

    return sorted(
        n for a in p._actions if isinstance(a, argparse._SubParsersAction) for n in a.choices
    )


def test_every_command_of_the_parser_has_a_flow_or_a_reason():
    cmds = parser_commands()
    problems = flows.command_problems(cmds)
    # commands that exist in the parser of THIS checkout but not in COMMANDS must fail the test
    assert problems == [], problems
    assert flows.command_problems([*cmds, "brand-new-command"]) == [
        "command `brand-new-command` has no flow and no reason (add it to COMMANDS)"
    ]
    saved = dict(flows.COMMANDS)
    try:
        flows.COMMANDS["x"] = ((), "")
        flows.COMMANDS["y"] = (("no-such-op",), "")
        got = flows.command_problems(cmds)
        assert any("no operation and no reason" in p for p in got) and any(
            "unknown operation" in p for p in got
        )
    finally:
        flows.COMMANDS.clear()
        flows.COMMANDS.update(saved)


def test_the_flows_are_scenarios_of_the_matrix():
    sc = {s["id"]: s for s in json.loads((ROOT / "qa/matrix/matrix.json").read_text())["scenarios"]}
    for f in flows.generate():
        s = sc[f"FLOW-{f['id']}"]
        assert (
            s["group"] == "FLOW"
            and "flow_run.py" in s["steps"]
            and "FLOW DONE" in " ".join(s["expect"])
        )
        assert json.loads(s["steps"].split('flow_run.py" ', 1)[1].strip("'")) == f


# ------------------------------------------------------------------ the runner


def test_the_faults_damage_a_workspace_the_way_a_crash_would(tmp_path):
    ws = tmp_path
    ctx = types.SimpleNamespace(ws=ws)
    assert "nothing" in flow_run.inject(ctx, "truncate-leaderboard")
    assert "nothing" in flow_run.inject(ctx, "delete-run")
    (ws / "runs" / "r0" / "top1").mkdir(parents=True)
    (ws / "runs" / "r0" / "leaderboard.json").write_text('{"a": "' + "x" * 100 + '"}')
    (ws / "runs" / "r0" / "top1" / "config.yaml").write_text("k: " + "v" * 100)
    (ws / "trials" / "t1").mkdir(parents=True)
    (ws / "trials" / "t1" / "metrics.jsonl").write_text('{"epoch": 1}\n' * 20)
    before = (ws / "runs/r0/leaderboard.json").stat().st_size
    assert "cut" in flow_run.inject(ctx, "truncate-leaderboard")
    assert (ws / "runs/r0/leaderboard.json").stat().st_size == before // 2
    assert "cut" in flow_run.inject(ctx, "truncate-config") and "cut" in flow_run.inject(
        ctx, "truncate-trial"
    )
    assert "deleted r0" in flow_run.inject(ctx, "delete-run") and not (ws / "runs" / "r0").exists()


class FakeCtx:
    def __init__(self, a, ws):
        self.a, self.ws, self.stdio = a, ws, None


def run_flow(monkeypatch, tmp_path, flow, outcomes, capsys):
    """Run flow_run.main with row.run_op answering from `outcomes` (Res, or an exception to raise)."""
    seen = []
    it = iter(outcomes)

    def run_op(ctx, call):
        seen.append((ctx.a.operation, ctx.a.entry, call is not None))
        out = next(it)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(flow_run.row, "Ctx", lambda a: FakeCtx(a, tmp_path))
    monkeypatch.setattr(flow_run.row, "tool_entry", lambda ctx: lambda *a, **k: None)
    monkeypatch.setattr(flow_run.row, "run_op", run_op)
    monkeypatch.setattr(flow_run, "R", flow_run.lib.Report("FLOW"))
    monkeypatch.setattr(sys, "argv", ["flow_run.py", json.dumps(flow)])
    rc = flow_run.main()
    return rc, seen, capsys.readouterr().out


def res(ok, text="done", rc=0):
    return flow_run.row.Res(ok, text, rc)


FLOW = {
    "id": "T",
    "steps": [
        {"op": "design", "entry": "cli"},
        {"op": "explain", "entry": "mcp-stdio"},
        {"op": "plan", "entry": "cli"},
        {"op": "report", "entry": "mcp-stdio"},
    ],
    "fault": None,
}


def test_a_clean_flow_runs_each_step_through_its_entry(monkeypatch, tmp_path, capsys):
    rc, seen, out = run_flow(monkeypatch, tmp_path, FLOW, [res(True)] * 4, capsys)
    assert rc == 0 and "FLOW DONE ok=4 bad=0" in out
    assert seen == [
        ("design", "cli", False),
        ("explain", "mcp-stdio", True),
        ("plan", "cli", False),
        ("report", "mcp-stdio", True),
    ]


def test_without_a_fault_the_first_failing_step_ends_the_flow(monkeypatch, tmp_path, capsys):
    rc, seen, out = run_flow(
        monkeypatch, tmp_path, FLOW, [res(True), res(False, "boom", 1)], capsys
    )
    assert rc == 1 and "BAD step 2 explain via mcp-stdio" in out and len(seen) == 2
    rc, _, out = run_flow(
        monkeypatch,
        tmp_path,
        FLOW,
        [res(True), flow_run.row.Fail("traceback reached the user")],
        capsys,
    )
    assert rc == 1 and "BAD step 2" in out
    rc, _, out = run_flow(monkeypatch, tmp_path, FLOW, [flow_run.row.Skip("no GPU")], capsys)
    assert rc == 77 and "ROW SKIP no GPU" in out


def test_after_a_fault_a_clean_refusal_is_fine_and_a_traceback_is_not(
    monkeypatch, tmp_path, capsys
):
    faulty = {**FLOW, "fault": {"after": 0, "kind": "delete-run"}}
    (tmp_path / "runs" / "r0").mkdir(parents=True)
    rc, _, out = run_flow(
        monkeypatch,
        tmp_path,
        faulty,
        [
            res(True),
            res(False, "the run is gone: run design again", 1),
            res(True),
            flow_run.row.Fail("x"),
        ],
        capsys,
    )
    assert rc == 0, out
    assert "FAULT delete-run: deleted r0" in out and "refused cleanly" in out
    (tmp_path / "runs" / "r0").mkdir(parents=True)
    rc, _, out = run_flow(
        monkeypatch,
        tmp_path,
        faulty,
        [
            res(True),
            res(False, "Traceback (most recent call last):\n boom", 1),
            res(True),
            res(True),
        ],
        capsys,
    )
    assert rc == 1 and "BAD step 2 explain via mcp-stdio (after the fault)" in out
    (tmp_path / "runs" / "r0").mkdir(parents=True)
    rc, _, out = run_flow(
        monkeypatch, tmp_path, faulty, [res(True), res(False, "", 1), res(True), res(True)], capsys
    )
    assert rc == 1 and "failed silently" in out
    (tmp_path / "runs" / "r0").mkdir(parents=True)
    rc, _, out = run_flow(
        monkeypatch,
        tmp_path,
        faulty,
        [res(True), RuntimeError("Traceback (most recent call last)"), res(True), res(True)],
        capsys,
    )
    assert rc == 1 or "refused cleanly" in out


@pytest.mark.parametrize("level,has", [("quick", False), ("standard", True), ("full", True)])
def test_levels_run_the_flows_from_standard_up(level, has):
    import release_qa as rq

    groups = rq.LEVELS[level]["groups"]  # "" = every group
    assert (groups == "" or "FLOW" in groups.split(",")) is has
