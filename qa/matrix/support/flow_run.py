"""FLOW_<id>: one generated flow (qa/matrix/flows.py) in ONE workspace, step by step.

Usage: flow_run.py '<json of the flow>'

Each step is run by the engine of the PW rows (`row.run_op`), through the entry the flow names,
on the state the earlier steps left. Without a fault every step must succeed. A seeded fault
(a state file cut in half, a run folder deleted) is injected after the step it names; after it a
step may succeed or refuse, but a traceback, a hang or a silent failure is a BAD.
"""

import json
import os
import shutil
import sys
import types

import lib
import row

R = lib.Report("FLOW")


def inject(ctx, kind: str) -> str:
    """Damage the workspace the way a crash or a careless edit would. Returns what was done."""
    ws = ctx.ws
    targets = {
        "truncate-leaderboard": sorted(ws.glob("runs/*/leaderboard.json")),
        "truncate-config": sorted(ws.glob("runs/*/top*/config.yaml")),
        "truncate-trial": sorted(ws.glob("trials/*/metrics.jsonl"))
        + sorted(ws.glob("trials/*/*.json")),
    }
    if kind == "delete-run":
        runs = (
            sorted(p for p in (ws / "runs").glob("*") if p.is_dir())
            if (ws / "runs").is_dir()
            else []
        )
        if not runs:
            return "nothing to delete yet"
        shutil.rmtree(runs[0])
        return f"deleted {runs[0].name}"
    files = [p for p in targets[kind] if p.is_file() and p.stat().st_size > 8]
    if not files:
        return "nothing to damage yet"
    p = files[0]
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])
    return f"cut {p.relative_to(ws)} to half"


def main() -> int:
    flow = json.loads(sys.argv[1])
    a = types.SimpleNamespace(entry="cli", operation="design", data="tab-binary", failure="none",
                              pathstyle="absolute", env="container")  # fmt: skip
    ctx = row.Ctx(a)
    call = None
    fault = flow.get("fault")
    damaged = False
    try:
        for i, step in enumerate(flow["steps"]):
            a.entry, a.operation = step["entry"], step["op"]
            if a.entry == "mcp-stdio" and call is None:
                call = row.tool_entry(ctx)
            label = f"step {i + 1} {step['op']} via {step['entry']}" + (
                " (after the fault)" if damaged else ""
            )
            try:
                res = row.run_op(ctx, call if a.entry != "cli" else None)
            except row.Skip as e:
                print(f"ROW SKIP {e}")
                return 77
            except (row.Fail, RuntimeError, KeyError, ValueError) as e:
                if not damaged:
                    R.check(label, False, f"{type(e).__name__}: {e}")
                    break
                R.check(
                    label + ": refused cleanly", lib.TRACE not in str(e), f"{type(e).__name__}: {e}"
                )
                continue
            if res.ok:
                R.check(label, True)
            elif damaged:
                try:
                    row.check_graceful(label, res)
                    R.check(label + ": refused cleanly", True)
                except row.Fail as e:
                    R.check(label, False, str(e))
            else:
                R.check(label, False, res.text[-500:])
                break
            if fault and i == fault["after"]:
                print(f"FAULT {fault['kind']}: {inject(ctx, fault['kind'])}")
                damaged = True
    finally:
        if ctx.stdio is not None:
            ctx.stdio.close()
        for root, dirs, files in os.walk(ctx.ws):
            for n in dirs + files:
                try:
                    os.chmod(os.path.join(root, n), 0o755)
                except OSError:
                    pass
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
