"""Generated flows: a researcher's session as 4-7 real operations in a row, with entry switches and seeded faults.

    python qa/matrix/flows.py            # print the flows and the coverage
    python qa/matrix/flows.py --check    # exit 1 when coverage is incomplete

The single-operation rows (PW, EO) prove one step on a clean machine. Bugs of 2.10-2.15 lived
BETWEEN steps (a run made by the CLI that the MCP tool then read, a file left half written). A flow
runs real operations one after the other in the same workspace, through different entries.

* operations: the ones of `axes.yaml` that have a CLI and an MCP form and need nothing but a table
  (`OPS` below; each is executed by `qa/matrix/support/row.py:run_op`, the engine of the PW rows).
* coverage: every ordered pair (a, b) of operations that can follow each other is the adjacent pair
  of some flow (greedy, seeded, deterministic); every entry switch (cli -> mcp-stdio and back) occurs.
* faults: every third flow has one seeded fault between two steps (a state file cut in half, a run
  folder deleted). After it a step may succeed or refuse, but never hang, print a traceback or
  fail without a message.
* `COMMANDS` maps every command of the CLI parser to the operation(s) a flow runs or to the reason
  there is none; `tests/test_qa_flows.py` fails for a new command that has neither.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261224
MIN_STEPS, MAX_STEPS = 4, 7
ENTRIES = ("cli", "mcp-stdio")

# operation -> the entries that can do it (a subset of axes.yaml `requires`), and whether a flow may repeat it
OPS: dict[str, dict] = {
    "design": {"entries": ("cli", "mcp-stdio"), "repeat": False},
    "plan": {"entries": ("cli", "mcp-stdio"), "repeat": True},
    "check-spec": {"entries": ("mcp-stdio",), "repeat": True},
    "explain": {"entries": ("mcp-stdio",), "repeat": True},
    "export": {"entries": ("mcp-stdio",), "repeat": True},
    "trial": {"entries": ("cli", "mcp-stdio"), "repeat": True},
    "report": {"entries": ("cli", "mcp-stdio"), "repeat": True},
    "sweep": {"entries": ("cli", "mcp-stdio"), "repeat": True},
}
FAULTS = ("truncate-leaderboard", "truncate-config", "truncate-trial", "delete-run")

# every command of `dlnet --help`: the operations of a flow that run it, or why none does
COMMANDS: dict[str, tuple[tuple[str, ...], str]] = {
    "design": (("design",), ""),
    "plan": (("plan",), ""),
    "trials": (("trial", "report"), ""),
    "sweep": (("sweep",), ""),
    "mcp": (("check-spec", "explain", "export"), ""),
    "serve": (
        (),
        "the HTTP server is started by the S1/S3 stress rows and the MCP-http-* matrix rows",
    ),
    "ui": ((), "the dashboard is driven by the UI rows (UI-*, J-*-ui) and S1/S2"),
    "doctor": ((), "no state between steps: OPS-basics and CLI-doctor"),
    "info": ((), "no state between steps: CLI-info"),
    "import": ((), "reads a file once, no state between steps: IMP-* rows and CLI-import"),
    "selfcheck": ((), "no state between steps: OPS-basics"),
    "completion": ((), "prints a script: OPS-basics"),
    "quickstart": ((), "its own design on a synthetic table: OPS-basics"),
    "start": ((), "first-run flow: START-* rows"),
    "version": ((), "git release helper of a project: J-* project journeys"),
    "update": ((), "changes the installed program: update stage and LC/UPG rows"),
    "uninstall": ((), "removes the installed program: LC-* rows in fresh containers"),
    "env": ((), "scans and sets up the GPU environment: OPS-env and the gpu stage"),
    "chat": ((), "needs an agent CLI: OPS-chat with a fake one, agent stage with a real one"),
    "advise": ((), "needs an agent CLI: OPS-advisor"),
    "novelty": ((), "reads a package, writes nothing: CLI-novelty and the research rows"),
    "pack": ((), "writes a pack of finished runs: research rows"),
    "benchmark": ((), "own network against the baselines: research rows"),
    "colab": ((), "needs the colab program and a login: OPS-colab (the clear refusal)"),
    "example": ((), "opens or runs a shipped example: EO-*-example-* rows and J-* journeys"),
    "exp": ((), "an experiment needs a git project: the project journeys J-* and the agent stage"),
    "gan": ((), "own data kind: DD-gan"),
    "git": ((), "needs a git project: the project journeys J-* (git-commit rows)"),
    "github": (
        (),
        "writes to GitHub: never run by the QA of the installed product (no real GitHub write)",
    ),
    "ide": ((), "starts a web editor on a port: EO-*-ide-start rows"),
    "latex": ((), "prints a LaTeX table from a run: CLI-latex"),
    "mlflow": ((), "needs an MLflow server, never the real one: fake server rows (RES2)"),
    "notebook": ((), "writes a notebook from a run: EO-cli-notebook"),
    "paper": ((), "paper cards: EO-*-paper-check and OPS-paper"),
    "plot": ((), "draws a figure from a run: EO-*-plot"),
    "plugins": ((), "lists plugins, no state: CLI-plugins"),
    "project": ((), "a git project: the project journeys J-*"),
    "run-script": ((), "the runner of the QA rows itself: every matrix row uses it"),
    "skills": ((), "copies playbooks into a folder: CLI-skills"),
    "standalone": ((), "writes a stand-alone package: EO-cli-standalone"),
    "study": ((), "a study of variants on a GPU or long CPU run: the gpu stage (study mode)"),
    "toolbox": ((), "documentation of the toolbox functions: EO-*-toolbox-doc"),
    "unfold": ((), "own problem class: OPS-unfold"),
    "vendor": ((), "copies zoo code into a project: EO-*-vendor-add / vendor-check"),
    "worktree": ((), "needs a git project: EO-*-worktree-add"),
    "zoo": ((), "lists the module zoo, no state: CLI-zoo"),
}


def adjacent_pairs() -> list[tuple[str, str]]:
    return [(a, b) for a, b in itertools.product(OPS, OPS) if a != b or OPS[a]["repeat"]]


def _entry(op: str, prev: str | None, rng: random.Random, want_switch: bool) -> str:
    choices = list(OPS[op]["entries"])
    if prev in choices and prev is not None:
        other = [e for e in choices if e != prev]
        if want_switch and other:
            return other[0]
        return prev if not other or rng.random() < 0.5 else other[0]
    return rng.choice(choices)


def generate(seed: int = SEED) -> list[dict]:
    """Deterministic flows covering every ordered pair of operations."""
    rng = random.Random(seed)
    todo = set(adjacent_pairs())
    flows: list[dict] = []
    while todo:
        length = rng.randint(MIN_STEPS, MAX_STEPS)
        ops = [rng.choice(sorted({a for a, _ in todo}))]
        used = {ops[0]}
        while len(ops) < length:
            nxt = sorted(b for a, b in todo if a == ops[-1] and (OPS[b]["repeat"] or b not in used))
            if not nxt:  # no uncovered pair from here: continue with any allowed operation
                nxt = sorted(b for b in OPS if OPS[b]["repeat"] or b not in used)
            op = rng.choice(nxt)
            ops.append(op)
            used.add(op)
        for pair in itertools.pairwise(ops):
            todo.discard(pair)
        steps, prev = [], None
        for i, op in enumerate(ops):
            e = _entry(op, prev, rng, want_switch=i % 2 == 1)
            steps.append({"op": op, "entry": e})
            prev = e
        flows.append({"id": f"F{len(flows) + 1:02d}", "steps": steps, "fault": None})
    for i, f in enumerate(flows):
        if i % 3 == 2:
            f["fault"] = {
                "after": rng.randint(0, len(f["steps"]) - 2),
                "kind": FAULTS[(i // 3) % len(FAULTS)],
            }
    return flows


def coverage(flows: list[dict]) -> dict:
    """What the flows cover, computed from the flows alone (the proof the tests check)."""
    seen = set()
    switches = set()
    for f in flows:
        ops = [s["op"] for s in f["steps"]]
        seen |= set(itertools.pairwise(ops))
        es = [s["entry"] for s in f["steps"]]
        switches |= {(a, b) for a, b in itertools.pairwise(es) if a != b}
    need = set(adjacent_pairs())
    return {
        "pairs_missing": sorted(need - seen),
        "pairs": len(need),
        "switches": sorted(switches),
        "faults": sorted({f["fault"]["kind"] for f in flows if f["fault"]}),
    }


def problems(flows: list[dict]) -> list[str]:
    bad = []
    cov = coverage(flows)
    if cov["pairs_missing"]:
        bad.append(f"ordered pairs without a flow: {cov['pairs_missing']}")
    if {("cli", "mcp-stdio"), ("mcp-stdio", "cli")} - set(map(tuple, cov["switches"])):
        bad.append("an entry switch is never exercised")
    if set(FAULTS) - set(cov["faults"]):
        bad.append(f"faults never injected: {sorted(set(FAULTS) - set(cov['faults']))}")
    for f in flows:
        if not MIN_STEPS <= len(f["steps"]) <= MAX_STEPS:
            bad.append(f"{f['id']}: {len(f['steps'])} steps")
        ops = [s["op"] for s in f["steps"]]
        for s in f["steps"]:
            if s["entry"] not in OPS[s["op"]]["entries"]:
                bad.append(f"{f['id']}: {s['op']} cannot run through {s['entry']}")
        if len(set(ops)) != len(ops) and any(
            ops.count(o) > 1 and not OPS[o]["repeat"] for o in ops
        ):
            bad.append(f"{f['id']}: repeats an operation that cannot repeat")
    return bad


def command_problems(commands: list[str]) -> list[str]:
    """Every parser command has a flow operation or a written reason; every named operation exists."""
    bad = [
        f"command `{c}` has no flow and no reason (add it to COMMANDS)"
        for c in commands
        if c not in COMMANDS
    ]
    for c, (ops, why) in COMMANDS.items():
        if not ops and not why:
            bad.append(f"command `{c}`: no operation and no reason")
        bad += [f"command `{c}`: unknown operation {o}" for o in ops if o not in OPS]
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    flows = generate(args.seed)
    bad = problems(flows)
    if args.check:
        print("\n".join(bad) or f"ok: {len(flows)} flows")
        return 1 if bad else 0
    for f in flows:
        steps = " -> ".join(f"{s['op']}[{s['entry']}]" for s in f["steps"])
        fault = (
            f"  FAULT {f['fault']['kind']} after step {f['fault']['after'] + 1}"
            if f["fault"]
            else ""
        )
        print(f"{f['id']}: {steps}{fault}")
    print(json.dumps(coverage(flows)))
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry
    sys.exit(main())
