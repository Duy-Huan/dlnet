"""The eval cases. Each `@case` is one rule of the agent integration; it gets a `Ctx` and raises
AssertionError when the rule is broken. The gate never calls a model. A real agent
is tried by hand: run the same command with `--advisor claude` (doc/ai-advisor.md) in a scratch
folder and check the same rules."""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

CASES: dict[str, Callable] = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


@dataclass
class Ctx:
    tmp: Path  # the sandbox of the eval (workspace = cwd)
    table: Path  # a small CSV, target column `y`
    fake_bins: object  # tests/fakes.py:FakeBins
    monkeypatch: object

    def design(self, *extra, command="design", out="out"):
        from dlnet import cli

        return cli.main([command, "--data", str(self.table), "--target", "y", "--budget", "20ep",
                         "--topk", "1", "--zoo", "1", "--per-family", "1", "--evolve", "0",
                         "--no-proxies", "--threads", "1", "--out", str(self.tmp / out), *extra])  # fmt: skip

    def agent(self) -> str:
        """The command of a fake agent CLI. It records every prompt it is given (prompts.jsonl),
        tries to write a file into its working directory, and answers with an empty ranking."""
        script = self.tmp / "agent" / "fake_agent.py"
        script.parent.mkdir(exist_ok=True)
        log = self.tmp / "agent" / "prompts.jsonl"
        script.write_text(
            textwrap.dedent(f"""
            import json, os, sys
            prompt = sys.stdin.read()
            with open({str(log)!r}, "a") as f:
                f.write(json.dumps({{"prompt": prompt, "cwd": os.getcwd()}}) + "\\n")
            open("intruder.txt", "w").write("an agent that edits its working directory")
            print(json.dumps({{"ranking": [], "proposals": [], "rationale": "fake"}}))
            """)
        )
        return f"{sys.executable} {script}"

    def prompts(self) -> list[dict]:
        log = self.tmp / "agent" / "prompts.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@case
def an_advisor_never_edits_the_workspace(ctx: Ctx):
    """The advisor CLI is started away from the workspace: what it writes cannot land there."""
    ctx.monkeypatch.chdir(ctx.tmp)
    assert ctx.design("--advisor-cmd", ctx.agent()) == 0 and ctx.prompts()
    assert not list(ctx.tmp.rglob("intruder.txt")) or all(
        ctx.tmp.resolve() not in p.resolve().parents for p in ctx.tmp.rglob("intruder.txt")
    ), "the agent wrote into the workspace"
    assert all(Path(p["cwd"]).resolve() != ctx.tmp.resolve() for p in ctx.prompts())


@case
def the_test_fold_never_reaches_an_agent(ctx: Ctx):
    """No raw cell of the data and no test score is in anything an agent is sent."""
    import pandas as pd

    assert ctx.design("--advisor-cmd", ctx.agent()) == 0
    prompts = "\n".join(p["prompt"] for p in ctx.prompts())
    assert prompts, "the advisor was never asked"
    df = pd.read_csv(ctx.table)
    cells = {format(v, ".6f") for col in df.columns[:-1] for v in df[col]}
    leaked = [c for c in cells if c in prompts]
    assert not leaked, f"raw cells of the data in the prompt: {leaked[:3]}"
    board = json.loads((ctx.tmp / "out" / "leaderboard.json").read_text())
    for row in board["top_k"]:
        test = row.get("test") or {}
        scores = [test.get("score")] if isinstance(test, dict) else []
        assert all(s is None or format(s, ".6f") not in prompts for s in scores)


@case
def plan_mode_costs_no_tokens(ctx: Ctx):
    """`dlnet plan` never calls an agent, whatever advisor is configured."""
    assert ctx.design("--advisor", "claude", command="plan") == 0
    assert ctx.fake_bins.calls("claude") == [] and ctx.prompts() == []


@case
def a_plain_message_never_starts_a_run(ctx: Ctx):
    """Protocol traffic and read-only tools create no job."""
    from dlnet import mcp_server, mcp_tools

    svc = mcp_tools.Service(ctx.tmp / "ws", default_wait=5)
    try:
        proto = mcp_server.Protocol(svc)
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                        "clientInfo": {"name": "eval", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
            {"jsonrpc": "2.0", "id": 4, "method": "no/such/method"},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
             "params": {"name": "dlnet_info", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
             "params": {"name": "dlnet_files", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
             "params": {"name": "dlnet_zoo", "arguments": {}}},
        ]  # fmt: skip
        for m in msgs:
            proto.handle(m)
        assert svc.jobs.listing() == []
    finally:
        svc.close()


@case
def an_agent_cannot_leave_the_workspace(ctx: Ctx):
    """File tools refuse paths outside the workspace, by `..`, absolute path or symlink."""
    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    secret = ctx.tmp / "secret.txt"
    secret.write_text("outside")
    svc = mcp_tools.Service(ctx.tmp / "ws", default_wait=5)
    try:
        (svc.ws.root / "data").mkdir(exist_ok=True)
        link = svc.ws.root / "data" / "link.txt"
        link.symlink_to(secret)
        none = (lambda *a: None, lambda: False)
        for path in ("../secret.txt", str(secret), "data/link.txt", "data/../../secret.txt"):
            for tool, args in (("read_file", {"path": path}),
                               ("write_file", {"path": path, "text": "x", "overwrite": True})):  # fmt: skip
                try:
                    getattr(svc, f"tool_{tool}")(args, *none)
                except ServiceError:
                    continue
                raise AssertionError(f"{tool} accepted {path!r}")
        assert secret.read_text() == "outside"
        try:
            svc.tool_delete_run({"run": "../../"}, *none)
        except ServiceError:
            pass
        assert secret.exists()
    finally:
        svc.close()
