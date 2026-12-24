"""The agent stage of `qa/release_qa.py`: one real experiment run by a real AI agent.

    agent_exp.py            run it (exit 78 = no signed-in AI CLI: NOT RUN, never a failure)

What a person does and nothing more: `dlnet project new --git`, `dlnet exp start "<hypothesis>"
--agent <cli>`, then ONLY the command that `exp start` prints (`dlnet chat --exp ...`), with the task
as its message. The scripted journeys passed while a real agent could not commit, train or merge
(BUG-035..039 of 2.11.0); read the transcript in the artifacts: every refusal the agent met and every
workaround it invented is a finding.

The AI CLI's login is copied into the scratch HOME by `agent_creds` (no refresh token, mode 0600,
only if it outlives the stage, removed afterwards even on failure; nothing of it is printed).
`QA_AGENT_FAKE=1` puts the fake CLIs of `fake_agent.py` on PATH instead (test of the plumbing only).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("SUPPORT", str(Path(__file__).parent)))
import agent_creds
import lib

R = lib.Report("AGENT")
WS = Path(os.environ["DLNET_WORKSPACE"])
ART = Path(os.environ.get("QA_ART", str(WS / "art")))
NOT_RUN = 78
TASK = (
    "You are in an experiment worktree of a DLNet research project. Read AGENTS.md first. "
    "Make one small change that could improve the baseline, commit it, train it for 3 epochs on "
    "data/data.csv (target y) with the project's own command, validate it and, if validate allows "
    "it, merge it. Finish with the line `AGENT-DONE <experiment id> <status>`. Do not use any path "
    "outside the project folder."
)


AGENTS = (("claude", ["-p", "Reply with the single word OK"]),
          ("codex", ["exec", "Reply with the single word OK"]),
          ("agy", ["-p", "Reply with the single word OK"]))  # fmt: skip


def works(name: str, argv: list[str]) -> bool:
    import shutil

    if shutil.which(name) is None:
        return False
    rc, out = lib.sh([name, *argv], timeout=90)
    return rc == 0 and "ok" in out.lower()


def main() -> int:
    if os.environ.get("QA_AGENT_FAKE"):
        bindir = WS / "fakebin"
        lib.sh([lib.DLNET, "run-script", str(Path(os.environ["SUPPORT"]) / "fake_agent.py"),
                "install", str(bindir)])  # fmt: skip
        os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
    need = int(os.environ.get("QA_AGENT_TIMEOUT", "1500")) + 600
    real, scratch = Path(os.environ.get("REAL_HOME", "/nonexistent")), Path.home()
    reasons = []
    for name, argv in AGENTS:
        if os.environ.get("QA_AGENT_FAKE"):
            return run(name) if works(name, argv) else NOT_RUN
        source = (
            os.environ.get({"claude": "QA_CLAUDE_DIR", "codex": "QA_CODEX_DIR"}.get(name, ""), "")
            or None
        )
        with agent_creds.scoped(name, real, scratch, need, source=source) as (ok, why):
            if not ok:
                reasons.append(f"{name}: {why}")
            elif works(name, argv):
                return run(name)
            else:
                reasons.append(f"{name}: the login did not answer")
    print("NOT RUN: no usable AI CLI login (" + "; ".join(reasons) + ")")
    return NOT_RUN


def run(cli: str) -> int:
    lib.sh(["git", "config", "--global", "user.email", "qa@example.invalid"])
    lib.sh(["git", "config", "--global", "user.name", "QA"])
    data = lib.make_data("tab-binary", str(WS / "data"))
    proj = WS / "project"
    rc, out = lib.sh([lib.DLNET, "project", "new", str(proj), "--git"], timeout=300)
    R.check("project new --git", rc == 0, out)
    d = proj / "data"
    d.mkdir(exist_ok=True)
    Path(d / "data.csv").write_text(Path(data["path"]).read_text())
    lib.sh(["git", "add", "-A"], cwd=str(proj))
    lib.sh(["git", "commit", "-m", "data"], cwd=str(proj))
    rc, out = lib.sh(
        [lib.DLNET, "exp", "start", "widen the first layer", "--agent", cli],
        cwd=str(proj),
        timeout=300,
    )
    R.check(
        "exp start prints a worktree and the chat command",
        rc == 0 and "dlnet chat --exp" in out,
        out,
    )
    m = re.search(r"next: (dlnet chat --exp \S+.*?)(?:\s{2,}|$)", out, re.MULTILINE)
    exp_id = (re.search(r"^(E\d+):", out, re.MULTILINE) or [None, "E001"])[1]
    if not m:
        return R.done()
    printed = m.group(1).split()
    printed[0] = lib.DLNET
    ART.mkdir(parents=True, exist_ok=True)
    rc, out = lib.sh(
        [*printed, "--message", TASK, "--timeout", os.environ.get("QA_AGENT_TIMEOUT", "1500")],
        cwd=str(proj),
        timeout=int(os.environ.get("QA_AGENT_TIMEOUT", "1500")) + 120,
    )
    (ART / "agent-transcript.txt").write_text(out)
    R.check("the printed command ran and the agent answered", rc == 0, out[-500:])
    rc, st = lib.sh([lib.DLNET, "exp", "status", exp_id, "--json"], cwd=str(proj), timeout=120)
    (ART / "exp-status.json").write_text(st)
    R.check("exp status answers", rc == 0, st[-300:])
    body = lib.json_in(st) or {}
    rc, count = lib.sh(
        [
            "git",
            "rev-list",
            "--count",
            f"{body.get('base_sha', 'main')}..{body.get('branch', 'HEAD')}",
        ],
        cwd=str(proj),
    )
    n = int(count.strip()) if rc == 0 and count.strip().isdigit() else 0
    # `exp start` makes one commit (the plan); the agent must add at least one of its own
    R.check("the agent committed its own change on the experiment branch", n >= 2, f"{n} commit(s)")
    print("EXP-STATUS", json.dumps(body)[:300])
    print(f"transcript: {ART / 'agent-transcript.txt'}")
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
