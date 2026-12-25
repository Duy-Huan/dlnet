"""OPS_<name>: one operation of the product end to end, with every branch the CLI offers.

basics | trials | sweep | env | unfold | advisor | chat | colab | uninstall | paper
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import lib

D = lib.DLNET


def work():
    d = Path(os.environ["SCRATCH"]) / "ops"
    d.mkdir(parents=True, exist_ok=True)
    return d


def jload(text):
    return lib.json_in(text)


def base_run(w, budget="8s"):
    data = lib.make_data("tab-binary", str(w / "ws" / "data"))
    out = w / "ws" / "runs" / "r0"
    rc, o = lib.sh(lib.design_argv(data, str(out), budget=budget), timeout=400)
    pkgs = sorted(p for p in out.glob("top*") if p.is_dir())
    return data, out, (pkgs[0] if pkgs else None), rc, o


def basics():
    rep = lib.Report("OPS_BASICS")
    w = work()
    rc, o = lib.sh([D, "--version"])
    rep.check("--version", rc == 0 and o.startswith("dlnet "), o)
    rc, o = lib.sh([D, "info", "--json"])
    info = jload(o) or {}
    rep.check("info --json", rc == 0 and info.get("version"), o[-200:])
    rc, o = lib.sh([D, "doctor", "--json"], timeout=300)
    rep.check(
        "doctor --json runs and does not crash",
        rc in (0, 1) and lib.TRACE not in o and jload(o) is not None,
        o[-300:],
    )
    rc, o = lib.sh([D, "selfcheck"], timeout=300)
    rep.check("selfcheck passes on a fresh install", rc == 0, o[-400:])
    for sh_ in ("bash", "zsh", "fish"):
        rc, o = lib.sh([D, "completion", sh_])
        rep.check(f"completion {sh_}", rc == 0 and len(o) > 200 and "design" in o, o[:100])
    rc, o = lib.sh([D, "zoo", "--json"])
    zoo = jload(o) or []
    rep.check("zoo --json lists the modules", rc == 0 and len(zoo) > 50, f"{len(zoo)} modules")
    rc, o = lib.sh([D, "quickstart", "--out", str(w / "qs")], timeout=600)
    rep.check(
        "quickstart finishes offline",
        rc == 0 and (w / "qs").exists() and lib.TRACE not in o,
        o[-400:],
    )
    boards = list((w / "qs").rglob("leaderboard.json"))
    rep.check(
        "quickstart leaves a leaderboard",
        bool(boards),
        list((w / "qs").iterdir()) if (w / "qs").exists() else "no dir",
    )
    return rep.done()


def _tid(body):
    t = body.get("id") or body.get("trial") or ""
    return t.get("id", "") if isinstance(t, dict) else t


def trials():
    rep = lib.Report("OPS_TRIALS")
    w = work()
    data, _, pkg, rc, o = base_run(w)
    rep.check("a design to train from", rc == 0 and pkg, o[-300:])
    ws = str(w / "ws")
    common = [D, "trials", "--workspace", ws]
    train = [
        *common,
        "train",
        "--package",
        str(pkg),
        "--data",
        data["path"],
        "--target",
        "y",
        "--json",
    ]
    rc, o = lib.sh([*train, "--epochs", "3"], timeout=400)
    t1 = jload(o) or {}
    tid = _tid(t1)
    rep.check("train finishes and names a trial", rc == 0 and tid, o[-400:])
    rc, o = lib.sh([*common, "list", "--json"])
    rep.check("list shows it", rc == 0 and tid in o, o[-300:])
    for action in ("show", "curve", "report", "logs"):
        rc, o = lib.sh([*common, action, tid])
        rep.check(f"{action}", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*train, "--epochs", "3", "--seed", "2"], timeout=400)
    t2 = _tid(jload(o) or {})
    rep.check("a second trial", rc == 0 and t2, o[-300:])
    rc, o = lib.sh([*common, "compare", tid, t2])
    rep.check("compare", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*common, "clone", tid, "--json"])
    rep.check("clone", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*common, "resume", tid])
    rep.check(
        "resume of a finished trial answers clearly", lib.TRACE not in o and o.strip(), o[-300:]
    )
    # a long trial that is cancelled mid-run, then resumed
    p = lib.spawn([*train[:-1], "--epochs", "40000", "--json"], log=str(w / "long.log"))
    time.sleep(8)
    rc, o = lib.sh([*common, "list", "--json", "--status", "running"])
    lst = jload(o)
    lst = lst.get("trials", []) if isinstance(lst, dict) else (lst or [])
    running = [r for r in lst if isinstance(r, dict) and r.get("id") not in (tid, t2)]
    rep.check("a long trial is listed as running", bool(running) or "running" in o, o[-300:])
    rid = (running[0] if running else {}).get("id", "")
    if rid:
        rc, o = lib.sh([*common, "cancel", rid])
        rep.check(
            "cancel from another process is refused clearly",
            lib.TRACE not in o and "another process" in o,
            o[-300:],
        )
        lib.stop(p)  # the owning process is stopped: the trial must not stay "running"
        time.sleep(3)
        rc, o = lib.sh([*common, "show", rid, "--json"])
        rep.check("a stopped trial is no longer running", '"running"' not in o, o[-300:])
        rc, o = lib.sh([*common, "resume", rid])
        rep.check("resume of a stopped trial answers", lib.TRACE not in o and o.strip(), o[-300:])
    lib.stop(p)
    rc, o = lib.sh([*common, "promote", tid])
    rep.check("promote answers", lib.TRACE not in o and o.strip(), o[-300:])
    rc, o = lib.sh([*common, "delete", t2])
    rep.check("delete", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*common, "list", "--json"])
    rep.check("the deleted trial is gone, the other stays", t2 not in o and tid in o, o[-300:])
    return rep.done()


def sweep():
    rep = lib.Report("OPS_SWEEP")
    w = work()
    data, _, pkg, rc, o = base_run(w)
    rep.check("a design to sweep over", rc == 0 and pkg, o[-300:])
    ws = str(w / "ws")
    common = [D, "sweep", "--workspace", ws]
    rc, o = lib.sh([*common, "plan", "--package", str(pkg), "--space", "lr=0.001,0.003", "--json"])
    plan = jload(o) or {}
    rep.check("plan", rc == 0 and lib.TRACE not in o and plan, o[-300:])
    rc, o = lib.sh([*common, "run", "--package", str(pkg), "--data", data["path"], "--target", "y",
                    "--space", "lr=0.001,0.003", "--epochs", "2", "--seeds", "2", "--json"], timeout=600)  # fmt: skip
    sw = jload(o) or {}
    sid = sw.get("id") or sw.get("sweep") or ""
    rep.check("run finishes", rc == 0 and sid, o[-500:])
    rc, o = lib.sh([*common, "list", "--json"])
    rep.check("list", rc == 0 and sid in o, o[-300:])
    for action in ("show", "rank"):
        rc, o = lib.sh([*common, action, sid])
        rep.check(action, rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*common, "promote", sid])
    rep.check("promote answers", lib.TRACE not in o and o.strip(), o[-300:])
    rc, o = lib.sh([*common, "cancel", sid])
    rep.check("cancel of a finished sweep answers", lib.TRACE not in o and o.strip(), o[-300:])
    rc, o = lib.sh([*common, "delete", sid])
    rep.check("delete", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([*common, "plan", "--package", str(pkg), "--space", "lr="])
    rep.check(
        "a bad space is refused in one line", rc != 0 and lib.TRACE not in o and o.strip(), o[-300:]
    )
    return rep.done()


def env():
    rep = lib.Report("OPS_ENV")
    for action, extra in (("scan", []), ("plan", []), ("status", []), ("setup", ["--dry-run"])):
        rc, o = lib.sh([D, "env", action, "--json", *extra], timeout=120)
        rep.check(f"env {action}", lib.TRACE not in o and o.strip(), o[-300:])
    rc, o = lib.sh([D, "env", "setup", "--dry-run", "--wheel", "cpu", "--no-check"])
    rep.check(
        "setup --dry-run --wheel cpu answers with the wheel it chose",
        ("cpu" in o.lower() or "no pip" in o) and lib.TRACE not in o,
        o[-300:],
    )
    rc, o = lib.sh([D, "env", "setup", "--auto"], timeout=60)
    rep.check("setup --auto does nothing without a GPU", rc == 0 and lib.TRACE not in o, o[-300:])
    return rep.done()


def unfold():
    rep = lib.Report("OPS_UNFOLD")
    import numpy as np

    w = work()
    rng = np.random.default_rng(0)
    m, n, N = 20, 40, 400
    A = rng.normal(size=(m, n)) / np.sqrt(m)
    X = rng.normal(size=(N, n)) * (rng.random((N, n)) < 0.1)
    Y = X @ A.T + 0.01 * rng.normal(size=(N, m))
    np.savez(w / "p.npz", A=A.astype(np.float32), Y=Y.astype(np.float32), X=X.astype(np.float32))
    rc, o = lib.sh(
        [
            D,
            "unfold",
            "--data",
            str(w / "p.npz"),
            "--layers",
            "2,4",
            "--epochs",
            "6",
            "--seeds",
            "2",
            "--topk",
            "1",
            "--out",
            str(w / "o"),
        ],
        timeout=600,
    )
    b = lib.read_json(w / "o" / "leaderboard.json") or {}
    rep.check("unfold finishes", rc == 0 and b.get("top_k"), o[-400:])
    row = (b.get("top_k") or [{}])[0]
    rep.check(
        "the leaderboard compares with ISTA / FISTA at the same depth",
        set(row.get("baselines_same_K", {})) >= {"ista", "fista"},
        row.keys(),
    )
    rc, o = lib.sh([D, "unfold", "--data", str(w / "missing.npz")])
    rep.check(
        "a missing file is one clean line", rc != 0 and lib.TRACE not in o and o.strip(), o[-200:]
    )
    return rep.done()


def advisor():
    rep = lib.Report("OPS_ADVISOR")
    w = work()
    data = lib.make_data("tab-binary", str(w / "d"))
    fake = w / "fake_agent.py"
    fake.write_text(
        "import json,sys\nsys.stdin.read()\n"
        'print(json.dumps({"ranking": ["c0", "nope"], "proposals": [{"op": "seq", "body": [{"op": "mlp", "width": 32, "depth": 2, "act": "gelu", "dropout": 0.0}]}, {"op": "does_not_exist"}], "rationale": "qa"}))\n'
    )
    cmd = f"{D} run-script {fake}"
    rc, o = lib.sh(
        [
            D,
            "design",
            "-d",
            data["path"],
            "-t",
            "y",
            "-b",
            "10s",
            "-k",
            "1",
            "-o",
            str(w / "o"),
            "--advisor-cmd",
            cmd,
            "--context",
            "qa",
        ],
        timeout=400,
    )
    rep.check(
        "a design with a fake advisor finishes",
        rc == 0 and (w / "o" / "leaderboard.json").is_file(),
        o[-500:],
    )
    rep.check(
        "the advisor's reply was read and the bad proposal reported, not fatal",
        "advisor" in o.lower() and lib.TRACE not in o,
        o[-500:],
    )
    rc, o = lib.sh(
        [
            D,
            "design",
            "-d",
            data["path"],
            "-t",
            "y",
            "-b",
            "8s",
            "-k",
            "1",
            "-o",
            str(w / "o2"),
            "--advisor-cmd",
            "/no/such/agent",
        ],
        timeout=400,
    )
    rep.check(
        "a missing advisor command does not stop the design",
        rc == 0 and (w / "o2" / "leaderboard.json").is_file() and lib.TRACE not in o,
        o[-500:],
    )
    rc, o = lib.sh(
        [
            D,
            "design",
            "-d",
            data["path"],
            "-t",
            "y",
            "-b",
            "8s",
            "-k",
            "1",
            "-o",
            str(w / "o3"),
            "--advisor",
            "claude",
        ],
        timeout=400,
    )
    rep.check(
        "--advisor claude without the claude CLI continues",
        rc == 0 and lib.TRACE not in o,
        o[-500:],
    )
    return rep.done()


def chat():
    """`dlnet chat` against a fake `claude` that replays a recorded stream (no model is called)."""
    rep = lib.Report("OPS_CHAT")
    w = work()
    ws, bin_dir, log = w / "chatws", w / "chatbin", w / "chat-argv.log"
    bin_dir.mkdir(parents=True, exist_ok=True)
    stream = [
        {"type": "system", "subtype": "init", "session_id": "6da7d995-4853-4ecf-b525-b8d059be7116",
         "model": "fake-model", "mcp_servers": [{"name": "dlnet", "status": "connected"}]},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__dlnet__dlnet_info", "input": {}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "{\"dlnet\": \"x\"}"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "DLNet answered"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "DLNet answered",
         "usage": {"input_tokens": 3, "output_tokens": 2}},
    ]  # fmt: skip
    fake = bin_dir / "claude"
    fake.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$FAKE_LOG"\n'
        'if [ -n "$FAKE_FAIL" ]; then echo "boom: cannot continue" >&2; exit 1; fi\n'
        "cat <<'EOF'\n" + "\n".join(json.dumps(line) for line in stream) + "\nEOF\n"
    )
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(log)}
    base = [D, "chat", "--workspace", str(ws)]
    rc, o = lib.sh(
        [*base, "--message", "Call dlnet_info", "--json", "--model", "fake-model"], env=env
    )
    doc = jload(o) or {}
    rep.check(
        "one message with --json is one document", rc == 0 and doc.get("status") == "done", o[-400:]
    )
    rep.check(
        "the tool call and the answer are in it",
        doc.get("text") == "DLNet answered"
        and any(e.get("name") == "dlnet_info" for e in doc.get("events", [])),
        o[-400:],
    )
    uid = doc.get("session", "")
    rep.check(
        "the chat is stored in the workspace", (ws / "chats" / uid / "meta.json").is_file(), uid
    )
    rc, o = lib.sh([*base, "--list"], env=env)
    rep.check("--list shows the chat", rc == 0 and uid in o and "Call dlnet_info" in o, o[-300:])
    rc, o = lib.sh(
        [*base, "--session", uid[:8], "--message", "and again", "--permission", "full"], env=env
    )
    rep.check(
        "a second message, by the first characters of the chat id, prints the answer",
        rc == 0 and "DLNet answered" in o,
        o[-300:],
    )
    calls = log.read_text().splitlines() if log.exists() else []
    rep.check(
        "the first turn is read-only with a strict MCP config, the second resumes at level full",
        len(calls) == 2
        and "--strict-mcp-config" in calls[0]
        and "--tools" in calls[0]
        and "--session-id" in calls[0]
        and "--resume 6da7d995" in calls[1]
        and "--dangerously-skip-permissions" in calls[1],
        "\n".join(calls)[-500:],
    )
    rc, o = lib.sh([*base, "--message", "x", "--json"], env={**env, "FAKE_FAIL": "1"})
    doc = jload(o) or {}
    rep.check(
        "a failing agent CLI is an error document and exit 1, not a traceback",
        rc == 1
        and doc.get("status") == "error"
        and "boom" in (doc.get("error") or {}).get("message", "")
        and lib.TRACE not in o,
        o[-400:],
    )
    dlnet = shutil.which(D) or D  # found before PATH loses everything
    rc, o = lib.sh(
        [dlnet, "chat", "--workspace", str(ws), "--provider", "codex", "--message", "x"],
        env={**env, "PATH": str(w / "nowhere")},
    )
    rep.check(
        "a missing agent CLI says so",
        rc == 1 and "not on PATH" in o and lib.TRACE not in o,
        o[-300:],
    )
    rc, o = lib.sh([*base, "--message", "/model"], env=env)
    rep.check(
        "a terminal-only command is refused with exit 2", rc == 2 and "live terminal" in o, o[-300:]
    )
    return rep.done()


def colab():
    rep = lib.Report("OPS_COLAB")
    for action in ("status", "usage", "sessions", "settings"):
        rc, o = lib.sh([D, "colab", action, "--json"], timeout=60)
        rep.check(
            f"colab {action} without the colab program or a login",
            lib.TRACE not in o and o.strip(),
            o[-300:],
        )
    rc, o = lib.sh(
        [D, "sweep", "run", "--backends", "colab", "--package", "/nope", "--data", "/nope"]
    )
    rep.check(
        "a colab sweep without a login is refused in words",
        rc != 0 and lib.TRACE not in o and o.strip(),
        o[-300:],
    )
    return rep.done()


def uninstall():
    rep = lib.Report("OPS_UNINSTALL")
    claude = Path(os.environ.get("CLAUDE_CONFIG_DIR") or os.environ["HOME"]) / ".claude.json"
    lib.sh([D, "mcp", "register", "claude"])
    rc, o = lib.sh([D, "uninstall", "--dry-run"])
    rep.check(
        "uninstall --dry-run prints a plan", rc == 0 and lib.TRACE not in o and o.strip(), o[-400:]
    )
    rep.check(
        "a dry run removes nothing",
        claude.is_file() and "dlnet" in claude.read_text(),
        "the client entry is gone",
    )
    rc, o = lib.sh([D, "uninstall", "--purge-workspace", "/tmp/not-the-workspace", "--dry-run"])
    rep.check(
        "--purge-workspace must name the workspace exactly",
        lib.TRACE not in o and ("workspace" in o.lower()),
        o[-300:],
    )
    rc, o = lib.sh([D, "uninstall", "--json", "--dry-run"])
    rep.check("--json prints JSON", jload(o) is not None, o[-200:])
    rc, o = lib.sh([D, "update", "--check", "--json"], timeout=90)
    rep.check(
        "update --check answers with 0, 1 or 2 and no traceback",
        rc in (0, 1, 2) and lib.TRACE not in o,
        o[-300:],
    )
    return rep.done()


def paper():
    rep = lib.Report("OPS_PAPER")
    import net_cards

    w = work()
    card = w / "qa.yaml"
    card.write_text(net_cards.CARD)
    rc, o = lib.sh([D, "paper", "check", str(card)])
    rep.check("check passes on a matching card", rc == 0 and "QA-MLP" in o, o[-300:])
    rc, o = lib.sh([D, "paper", "check", str(card), "--json"])
    rep.check("check --json", rc == 0 and jload(o), o[-300:])
    bad = w / "bad.yaml"
    bad.write_text(net_cards.CARD.replace("params: 50", "params: 5000"))
    rc, o = lib.sh([D, "paper", "check", str(bad)])
    rep.check(
        "a card whose parameter count is off is reported (exit 1)",
        rc == 1 and "parameters" in o and lib.TRACE not in o,
        o[-300:],
    )
    broken = w / "broken.yaml"
    broken.write_text("paper: [unclosed\n  - {")
    rc, o = lib.sh([D, "paper", "check", str(broken)])
    rep.check(
        "a broken YAML card is one clean line",
        rc != 0 and lib.TRACE not in o and o.strip(),
        o[-300:],
    )
    rc, o = lib.sh(
        [D, "paper", "build", str(card), "--out", str(w / "built"), "--classes", "2"], timeout=300
    )
    rep.check("build writes a package", rc == 0 and list((w / "built").rglob("model.py")), o[-400:])
    rc, o = lib.sh([D, "paper", "check", str(w / "nope.yaml")])
    rep.check(
        "a missing card is one clean line", rc != 0 and lib.TRACE not in o and o.strip(), o[-300:]
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit({"basics": basics, "trials": trials, "sweep": sweep, "env": env, "unfold": unfold, "advisor": advisor, "chat": chat,
              "colab": colab, "uninstall": uninstall, "paper": paper}[sys.argv[1]]())  # fmt: skip
