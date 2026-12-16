"""Fake `claude`, `codex` and `agy` programs for the chat tests: scripts on PATH that log their argv
and replay recorded output (tests/data/chat/). Nothing here calls a model."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

DATA = Path(__file__).parent / "data" / "chat"

SCRIPT = """#!{python}
import json, os, sys, time
d = os.environ["FAKE_CHAT_DIR"]
name = os.path.basename(sys.argv[0])
log = os.path.join(d, name + ".argv.jsonl")
with open(log, "a") as fh:
    fh.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(),
                          "env": {{k: v for k, v in os.environ.items() if k.startswith(("MCP_", "DLNET"))}},
                          "config": [open(a).read() for a in sys.argv[1:] if a.endswith("mcp.json") and os.path.isfile(a)]}}) + "\\n")
n = sum(1 for _ in open(log))
plan = json.load(open(os.path.join(d, name + ".plan.json")))
step = plan[min(n, len(plan)) - 1]
if step.get("fixture"):
    sys.stdout.write(open(step["fixture"]).read())
for line in step.get("lines", []):
    print(line)
sys.stdout.flush()
sys.stderr.write(step.get("stderr", ""))
sys.stderr.flush()
if step.get("sleep"):
    time.sleep(step["sleep"])
sys.exit(step.get("code", 0))
"""


def install(tmp_path: Path, monkeypatch, provider: str, *steps: dict) -> Path:
    """Put a fake `provider` first on PATH. Each step is one call: {"fixture": name, "lines": [...],
    "stderr": str, "code": int, "sleep": seconds}; the last step repeats. Returns the argv log path."""
    folder = tmp_path / "fakebin"
    state = tmp_path / "fakestate"
    folder.mkdir(exist_ok=True)
    state.mkdir(exist_ok=True)
    prog = folder / provider
    prog.write_text(SCRIPT.format(python=sys.executable))
    prog.chmod(prog.stat().st_mode | stat.S_IEXEC)
    plan = []
    for step in steps:
        step = dict(step)
        if step.get("fixture"):
            step["fixture"] = str(DATA / step["fixture"])
        plan.append(step)
    (state / f"{provider}.plan.json").write_text(json.dumps(plan))
    monkeypatch.setenv("FAKE_CHAT_DIR", str(state))
    # the fakes are killed by the cancel and timeout tests: keep them out of the coverage run, a
    # killed measured process leaves a broken data file behind
    for name in ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    # the guard of conftest.py refuses a real claude/codex/agy: this folder holds the stand-ins
    __import__("conftest")._EXTRA_FAKE_DIRS.add(folder)
    return state / f"{provider}.argv.jsonl"


def calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
