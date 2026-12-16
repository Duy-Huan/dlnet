"""A fake agent CLI for the Chat tier: stands in for `claude`, `codex` and `agy` on PATH.

    fake_agent.py install DIR     write DIR/claude, DIR/codex, DIR/agy wrappers (run on any Python)
    fake_agent.py claude|codex|agy [args...]   behave like that CLI, with no network and no login

It answers a prompt with a streamed JSON-lines reply (text deltas, one tool call that edits a file
in the current directory, a usage record), so the Chat page can be tested end to end. The wire
format follows each CLI's documented JSON stream; when v2.7.0 settles the runner's exact protocol,
adjust `events()` here, nowhere else. `FAKE_AGENT_SLOW=1` makes it pause between events (to
test streaming and cancel). The edit it makes is `fake_agent_edit.txt`, so Undo has something to undo.
"""

import json
import os
import sys
import time
from pathlib import Path

NAMES = ("claude", "codex", "agy")
MODELS = {"claude": ["fake-sonnet", "fake-opus"], "codex": ["fake-gpt"], "agy": ["fake-gemini"]}


def install(dest: str) -> int:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    me = Path(__file__).resolve()
    for n in NAMES:
        w = d / n
        w.write_text(f'#!/bin/sh\nexec dlnet run-script "{me}" {n} "$@"\n')
        w.chmod(0o755)
    print(f"fake agents in {d}: {', '.join(NAMES)}")
    return 0


def events(name: str, prompt: str, model: str) -> list[dict]:
    target = Path.cwd() / "fake_agent_edit.txt"
    before = target.read_text() if target.exists() else ""
    after = before + f"edited by fake {name}: {prompt[:40]}\n"
    usage = {"input_tokens": 120 + len(prompt), "output_tokens": 48, "cache_read_input_tokens": 0}
    return [
        {"type": "system", "subtype": "init", "session_id": f"fake-{name}-1", "model": model},
        {"type": "assistant", "delta": f"Fake {name} here. "},
        {"type": "assistant", "delta": "I will edit one file."},
        {
            "type": "tool_use",
            "name": "Edit",
            "input": {"file_path": str(target), "old": before, "new": after},
        },
        {"type": "tool_result", "ok": True},
        {"type": "result", "subtype": "success", "usage": usage, "total_cost_usd": 0.0012},
    ]


def run(name: str, args: list[str]) -> int:
    if "--version" in args:
        print(f"fake-{name} 0.0.1")
        return 0
    if "--list-models" in args or "models" in args:
        print("\n".join(MODELS[name]))
        return 0
    model = args[args.index("--model") + 1] if "--model" in args else MODELS[name][0]
    prompt = args[-1] if args and not args[-1].startswith("-") else sys.stdin.read()
    for ev in events(name, prompt, model):
        if ev["type"] == "tool_use":
            Path(ev["input"]["file_path"]).write_text(ev["input"]["new"])
        print(json.dumps(ev), flush=True)
        if os.environ.get("FAKE_AGENT_SLOW"):
            time.sleep(1.0)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "install":
        sys.exit(install(sys.argv[2]))
    sys.exit(run(sys.argv[1], sys.argv[2:]))
