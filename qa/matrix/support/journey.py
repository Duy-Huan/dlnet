"""User journeys J1..J11 of the QA matrix, each driven through one entry point (v2.10.0).

    journey.py J3 ui              # run journey J3 through the dashboard, against the installed product
    journey.py J3 ui --dry-run    # print the plan (no product, no files): what the tests check

A journey is a list of steps. A `setup` step prepares the world the way the user's own tools would
(data, git, a scripted MLflow server) and runs the same for every entry. An `act` step is the thing the
journey is about and goes through the ENTRY: `cli` (the command), `ui` (the dashboard: `/api/command`
for a command, `/api/tool/<tool>` for a tool) or `mcp-stdio` / `mcp-http` (an MCP tool). A step with a
`command` can be driven by cli and ui, one with a `tool` by ui and both MCP transports; a step with only
a `fn` says its `entries` itself. `valid_entries()` is what axes.yaml lists, and the test compares them.

Exit codes: 0 pass, 1 fail, 2 bad request, 77 skipped (a precondition of the target), 78 not run (the
agent journey without a signed-in AI CLI). Prints `JOURNEY_<ID>_<ENTRY> DONE ok=N bad=M`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# a clean image has no git identity: `git commit` of the journeys needs one
GIT_IDENTITY = {"GIT_AUTHOR_NAME": "qa", "GIT_AUTHOR_EMAIL": "qa@example.org",
                "GIT_COMMITTER_NAME": "qa", "GIT_COMMITTER_EMAIL": "qa@example.org"}  # fmt: skip
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ENTRIES = ("cli", "mcp-stdio", "mcp-http", "ui")
NOT_RUN_RC = 78
SKIP_RC = 77
LEAFGIT, UI_PORT, MCP_PORT = 8765, 8780, 8781
DONE = ("succeeded", "done")
ENDED = ("succeeded", "done", "failed", "error", "cancelled", "interrupted", "lost")


class Fail(Exception):
    pass


class Skip(Exception):
    pass


class NotRun(Exception):
    pass


@dataclass
class Step:
    name: str
    kind: str = "act"  # setup | act
    command: str | None = None
    values: dict = field(default_factory=dict)
    tool: str | None = None
    args: dict = field(default_factory=dict)
    fn: Callable | None = None
    entries: tuple[str, ...] = ()  # fn steps only: the entries it can be driven by
    note: str = ""

    def forms(self) -> set[str]:
        if self.kind == "setup":
            return set(ENTRIES)
        out: set[str] = set(self.entries)
        if self.command:
            out |= {"cli", "ui"}
        if self.tool:
            out |= {"ui", "mcp-stdio", "mcp-http"}
        return out


@dataclass
class Journey:
    title: str
    steps: list[Step]
    tier: str = "automated"


def setup(name, fn, note=""):
    return Step(name, "setup", fn=fn, note=note)


def act(name, command=None, values=None, tool=None, args=None, fn=None, entries=(), note=""):
    return Step(name, "act", command, values or {}, tool, args or {}, fn, tuple(entries), note)


# ------------------------------------------------------------------ the context a running journey has


class Ctx:
    """Workspace, environment and the entry point of one run."""

    def __init__(self, entry: str, jid: str):
        import lib

        self.lib = lib
        self.entry, self.jid = entry, jid
        self.scratch = Path(os.environ["SCRATCH"])
        self.ws = self.scratch / "ws"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.env = dict(
            os.environ, DLNET_WORKSPACE=str(self.ws), PYTHONUNBUFFERED="1", **GIT_IDENTITY
        )
        self.ok = self.bad = 0
        self.procs: list[subprocess.Popen] = []
        self.server = None  # the ui / serve process of a ui / mcp-http entry
        self.stdio = None
        self.call = None
        self.base = None
        self.token = None
        self.port = None
        self.data: dict = {}

    # -- bookkeeping
    def check(self, what: str, ok: bool, detail: str = "") -> None:
        self.ok += bool(ok)
        self.bad += not ok
        print(
            f"  [{'ok' if ok else 'FAIL'}] {what}" + ("" if ok else f": {detail[-500:]}"),
            flush=True,
        )
        if not ok:
            raise Fail(what)

    def sh(self, argv, timeout=300, env=None, cwd=None):
        return self.lib.sh(argv, env=env or self.env, cwd=cwd or str(self.ws), timeout=timeout)

    def dlnet(self, *argv, timeout=300):
        return self.sh([self.lib.DLNET, *argv], timeout)

    def make_data(self, kind: str = "tab-binary") -> dict:
        self.data = self.lib.make_data(kind, str(self.ws / "data"))
        return self.data

    def rel(self, p) -> str:
        return os.path.relpath(p, self.ws)

    def spawn(self, argv, log: str, env=None):
        p = self.lib.spawn(argv, env=env or self.env, cwd=str(self.ws), log=str(self.scratch / log))
        self.procs.append(p)
        return p

    # -- the entry point
    def open_entry(self) -> None:
        """Start (once) what the entry needs: nothing for cli, a server for the others."""
        lib, e = self.lib, self.entry
        if e == "cli" or self.call is not None:
            return
        if e == "mcp-stdio":
            self.stdio = lib.Stdio(env=self.env, extra=["--workspace", str(self.ws)])
            r = self.stdio.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                               "clientInfo": {"name": "journey", "version": "1"}})  # fmt: skip
            assert "result" in r, r
            self.call = self._stdio_call
            return
        self.port = lib.free_port()
        self.token = "journey-token-0123456789abcdef"
        if e == "mcp-http":
            self.server = self.spawn([lib.DLNET, "serve", "--workspace", str(self.ws), "--token", self.token,
                                      "--port", str(self.port), "--max-jobs", "2"], "serve.log")  # fmt: skip
            self._wait(f"http://127.0.0.1:{self.port}/healthz")
            self._mcp_http_init()
            self.call = self._http_call
            return
        self.server = self.spawn([lib.DLNET, "ui", "--no-browser", "--workspace", str(self.ws),
                                  "--port", str(self.port)], "ui.log")  # fmt: skip
        self.base = f"http://127.0.0.1:{self.port}"
        self._wait(self.base + "/")
        import re

        page = lib.http("GET", self.base + "/")[1]
        self.token = re.search(r'name="dlnet-token" content="([^"]+)"', page).group(1)
        self.call = self._ui_call

    def close_entry(self, sig=signal.SIGTERM) -> None:
        if self.stdio is not None:
            if (
                sig == signal.SIGKILL
            ):  # a crash: the server and its trial die at once, no graceful close
                self.lib.stop(self.stdio.p, signal.SIGKILL)
            else:
                self.stdio.close()
            self.stdio = None
        if self.server is not None:
            self.lib.stop(self.server, sig)
            self.server = None
        self.call = None

    def _wait(self, url):
        if not self.lib.wait_http(url):
            log = (self.scratch / ("ui.log" if self.entry == "ui" else "serve.log")).read_text()[
                -400:
            ]
            raise Fail(f"the server did not start: {log}")

    def _stdio_call(self, tool, args, timeout=300):
        r = self.stdio.tool(tool, args, timeout=timeout)
        res = r.get("result") or {}
        text = self.lib.tool_text(r) or json.dumps(r.get("error") or r)
        return "result" in r and not res.get("isError"), text

    def _mcp_http_init(self):
        lib = self.lib
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.hdr = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json, text/event-stream",
        }
        _, _, hd = lib.http_h("POST", self.url, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "journey", "version": "1"}}}, self.hdr)  # fmt: skip
        self.hdr["Mcp-Session-Id"] = {k.lower(): v for k, v in hd.items()}.get("mcp-session-id")
        lib.http_h(
            "POST", self.url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, self.hdr
        )
        self.n = 0

    def _http_call(self, tool, args, timeout=300):
        self.n += 1
        st, text, _ = self.lib.http_h("POST", self.url, {"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                                                         "params": {"name": tool, "arguments": args}}, self.hdr, timeout)  # fmt: skip
        try:
            r = json.loads(text)
        except ValueError:
            return False, f"HTTP {st}: {text[:300]}"
        res = r.get("result") or {}
        body = "".join(c.get("text", "") for c in res.get("content", [])) or json.dumps(
            r.get("error") or r
        )
        return st == 200 and "result" in r and not res.get("isError"), body

    def _ui_call(self, tool, args, timeout=300):
        st, text = self.lib.http(
            "POST", f"{self.base}/api/tool/{tool}", args, {"X-DLNet-Token": self.token}, timeout
        )
        try:
            r = json.loads(text)
        except ValueError:
            return False, f"HTTP {st}: {text[:300]}"
        return st == 200 and r.get("ok") is True, json.dumps(r.get("result", r))

    def tool(self, tool: str, args: dict, timeout=400) -> tuple[bool, str]:
        """A tool through the entry; a tool that returns a job is followed until the job ends."""
        self.open_entry()
        args = dict(args)
        if "wait" in args and self.entry == "ui":
            args["wait"] = 0
        ok, text = self.call(tool, args, timeout)
        body = self.lib.json_in(text) or {}
        jid = body.get("job_id") if isinstance(body, dict) else None
        if ok and jid and body.get("status") not in ENDED:
            end = time.time() + timeout
            while time.time() < end:
                _, t2 = self.call("dlnet_job", {"job_id": jid, "wait": 5, "log_lines": 40}, 60)
                b = self.lib.json_in(t2) or {}
                if b.get("status") in ENDED:
                    return b.get("status") in DONE and b.get("ok") is not False, t2
                time.sleep(1)
            return False, "[timeout] the job did not finish"
        if ok and jid and body.get("status") in ENDED:
            return body.get("status") in DONE and body.get("ok") is not False, text
        return ok, text

    def command(self, command: str, values: dict, timeout=400) -> tuple[bool, str]:
        """A command through the entry: the CLI line (cli_schema.argv) or the dashboard's /api/command."""
        from dlnet import cli_schema

        if self.entry == "cli":
            rc, out = self.sh([self.lib.DLNET, *cli_schema.argv(command, values)], timeout)
            return rc == 0, out
        self.open_entry()
        st, text = self.lib.http("POST", f"{self.base}/api/command", {"command": command, "values": values},
                                 {"X-DLNet-Token": self.token}, 60)  # fmt: skip
        try:
            body = json.loads(text)
        except ValueError:
            return False, f"HTTP {st}: {text[:300]}"
        jid = (body.get("result") or body).get("job_id")
        if st != 200 or not jid:
            return False, json.dumps(body)[:500]
        end = time.time() + timeout
        while time.time() < end:
            _, raw = self.lib.http(
                "GET", f"{self.base}/api/job/log?id={jid}", None, {"X-DLNet-Token": self.token}, 30
            )
            got = self.lib.json_in(raw) or {}
            got = got.get("result") or got
            job = got.get("job") or {}
            if job.get("status") in ENDED:
                return job["status"] in DONE, got.get("text", "")
            time.sleep(1)
        return False, "[timeout] the job did not finish"

    def do(self, st: Step) -> tuple[bool, str]:
        """One act step through this entry: a command for cli / ui, a tool for the MCP transports."""
        if st.command and self.entry in ("cli", "ui"):
            return self.command(st.command, st.values)
        return self.tool(st.tool, st.args)

    def finish(self) -> None:
        self.close_entry()
        for p in self.procs:
            self.lib.stop(p)


# ------------------------------------------------------------------ helpers shared by the journeys


def ws_run_exists(c: Ctx, run: str, minimum: int = 1) -> bool:
    lb = c.ws / run / "leaderboard.json"
    if not lb.is_file():
        return False
    body = json.loads(lb.read_text())
    rows = (
        body.get("top_k") if isinstance(body, dict) else body
    )  # leaderboard.json: {"top_k": [...], ...}
    return isinstance(rows, list) and len(rows) >= minimum


def results(c: Ctx, run: str) -> None:
    """The run is visible through the entry (Results)."""
    if c.entry == "cli":
        c.check(f"{run}: leaderboard.json lists the networks", ws_run_exists(c, run))
        return
    if c.entry == "ui":
        c.open_entry()
        st, text = c.lib.http("GET", f"{c.base}/api/runs", None, {"X-DLNet-Token": c.token}, 30)
        c.check(f"the dashboard lists {run}", st == 200 and Path(run).name in text, text[-300:])
        return
    ok, text = c.tool("dlnet_leaderboard", {"run": run})
    c.check(f"dlnet_leaderboard shows {run}", ok and "top_k" in text, text)


def design_values(data, out, seed=1, budget="20s", topk=1) -> dict:
    v = {"data": data, "budget": budget, "topk": topk, "out": out, "seed": seed}
    return v


def design_step(name, data, out, **kw):
    v = design_values(data, out, **kw)
    a = {
        "data": data,
        "budget": v["budget"],
        "topk": v["topk"],
        "name": Path(out).name,
        "seed": v["seed"],
        "wait": 240,
    }
    return act(name, "design", {**v, "target": "y"}, "dlnet_design", {**a, "target": "y"})


def first_package(c: Ctx, run: str) -> Path:
    pk = sorted(p for p in (c.ws / run).glob("top*") if p.is_dir())
    c.check(f"{run} holds an exported package", bool(pk))
    return pk[0]


def trial_ids(c: Ctx) -> list[str]:
    return sorted(p.name for p in (c.ws / "trials").glob("tr-*") if p.is_dir())


def metric_rows(c: Ctx, tid: str) -> list[dict]:
    """The lines of trials/<id>/metrics.jsonl: one per epoch {epoch, train_loss, val, ...}, then a closing {final: true}."""
    f = c.ws / "trials" / tid / "metrics.jsonl"
    return (
        [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()] if f.is_file() else []
    )


def epochs_done(c: Ctx, tid: str) -> int:
    return len([r for r in metric_rows(c, tid) if "epoch" in r and not r.get("final")])


def number(v):
    """A validation score as a float: a number, or the first number of a {metric: value} dict."""
    if isinstance(v, dict):
        v = next((x for x in v.values() if isinstance(x, (int, float))), None)
    return float(v) if isinstance(v, (int, float)) else None


def final_score(c: Ctx, tid: str):
    """(last epoch's validation score, the epoch rows)."""
    rows = [r for r in metric_rows(c, tid) if "epoch" in r and not r.get("final")]
    return (number(rows[-1].get("val")) if rows else None), rows


def train_args(c: Ctx, pkg: Path, epochs: int, seed: int = 1) -> tuple[dict, dict]:
    """(CLI values, MCP args) of one training trial."""
    d = c.data
    rel = c.rel(pkg)
    return (
        {"action": "train", "package": rel, "data": c.rel(d["path"]), "target": "y", "epochs": epochs, "seed": seed, "json": True},
        {"package": rel, "data": c.rel(d["path"]), "target": "y", "epochs": epochs, "seed": seed, "wait": 0},
    )  # fmt: skip


def wait_epochs(c: Ctx, tid: str, n: int, seconds: float = 240) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if epochs_done(c, tid) >= n:
            return True
        time.sleep(0.5)
    return False


def start_trial(c: Ctx, pkg: Path, epochs: int, seed: int = 1) -> str:
    """Start a trial through the entry WITHOUT waiting; returns the trial id."""
    before = set(trial_ids(c))
    cv, ta = train_args(c, pkg, epochs, seed)
    if c.entry == "cli":
        c.spawn([c.lib.DLNET, "trials", "train", "--workspace", str(c.ws), "--package", cv["package"], "--data",
                 cv["data"], "--target", "y", "--epochs", str(epochs), "--seed", str(seed), "--json"], f"trial-{len(before)}.log")  # fmt: skip
    elif c.entry == "ui":
        c.open_entry()
        c.lib.http(
            "POST",
            f"{c.base}/api/command",
            {"command": "trials", "values": cv},
            {"X-DLNet-Token": c.token},
            60,
        )
    else:
        c.open_entry()
        c.call("dlnet_train", ta, 60)
    end = time.time() + 120
    while time.time() < end:
        new = sorted(set(trial_ids(c)) - before)
        if new:
            return new[0]
        time.sleep(0.5)
    raise Fail("the trial did not appear in trials/")


def trial_status(c: Ctx, tid: str) -> str:
    """The trial's status. trial.json is refreshed lazily (when a tool or `trials show` reads it), so an
    entry that has a server asks it (dlnet_trial); the CLI trial process writes the file itself."""
    if c.call is not None and c.entry != "cli":
        ok, text = c.call("dlnet_trial", {"trial": tid}, 60)
        body = c.lib.json_in(text) or {}
        body = body.get("trial", body) if isinstance(body, dict) else {}
        if ok and body.get("status"):
            return str(body["status"])
    f = c.ws / "trials" / tid / "trial.json"
    if not f.is_file():
        return "missing"
    return str(json.loads(f.read_text()).get("status"))


def trial_log(c: Ctx, tid: str) -> str:
    """What the trial folder and the newest job log say (for a failure message)."""
    out = []
    for f in (
        sorted((c.ws / "trials" / tid).glob("*.log"))[-1:]
        + sorted((c.ws / "jobs").glob("*.log"))[-1:]
    ):
        out.append(f"{f.name}: " + f.read_text(errors="replace")[-600:])
    return " | ".join(out)


def wait_trial(c: Ctx, tid: str, seconds: float = 300) -> str:
    end = time.time() + seconds
    while time.time() < end:
        s = trial_status(c, tid)
        if s in ("succeeded", "failed", "cancelled", "lost", "interrupted"):
            return s
        time.sleep(1)
    return "timeout"


# ------------------------------------------------------------------ J1 first use


def j1_version(c):
    rc, out = c.dlnet("--version")
    c.check("dlnet --version", rc == 0 and out.strip(), out)


def j1_data(c):
    c.make_data("tab-binary")
    c.check("sample data written", Path(c.data["path"]).is_file())


def j1_results(c):
    results(c, "runs/j1")


J1 = Journey("first use: install -> doctor -> sample data -> design -> Results", [
    setup("installed: dlnet --version", j1_version),
    act("dlnet doctor", "doctor", {"offline": True, "no_smoke": True}, "dlnet_doctor", {"offline": True, "smoke": False}),
    setup("sample data", j1_data),
    design_step("design on the sample", "data/data.csv", "runs/j1"),
    act("Results", fn=j1_results, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J2 HSI PhD lab


def j2_example(c):
    rc, out = c.dlnet("example", "list", "--json")
    c.check("example list answers", rc == 0, out)
    body = c.lib.json_in(out)
    items = body.get("examples", []) if isinstance(body, dict) else (body or [])
    ids = [e.get("id", "") for e in items if isinstance(e, dict)]
    c.check("example list names at least one example", bool(ids), out[-300:])
    pick = next((i for i in ids if i.startswith("hsi/")), None)
    if pick is None:
        print(
            "  note: this release has no built-in hsi/ example; opening the first example instead"
        )
        pick = ids[0]
    opened = c.scratch / "example"  # `example open` refuses a folder inside the workspace
    rc, out = c.dlnet("example", "open", pick, "--to", str(opened), "--name", "hsi-lab", "--json")
    c.check(f"example open {pick}", rc == 0 and opened.is_dir(), out)
    shutil.copytree(opened, c.ws / "labproj")  # the researcher's own project folder
    c.check("the project is in the workspace", (c.ws / "labproj").is_dir())


def j2_data(c):
    c.make_data("hsi")
    c.check("an HSI scene is in the workspace", Path(c.data["path"]).is_file())


def j2_compare(c):
    rows = {}
    for run in ("runs/h1", "runs/h2"):
        lb = json.loads((c.ws / run / "leaderboard.json").read_text())
        rows[run] = lb
        c.check(f"{run} has a Top-K", bool(lb.get("top_k")))
    print(
        "  seeds 1 and 2 designed on the same scene; both leaderboards exist and are compared by `dlnet latex`/plot"
    )


def j2_figure(c):
    _, out = c.dlnet("plot", "list", "--json")
    plots = c.lib.json_in(out) or []
    name = next((p["name"] for p in plots if p.get("from_run")), None)
    c.check("a plot that reads a run exists", name is not None, out)
    ok, text = c.command(
        "plot", {"action": "show", "name": name, "run_dir": "runs/h1", "out": "figs/fig1.svg"}
    )
    c.check(f"plot show {name}", ok and (c.ws / "figs" / "fig1.svg").is_file(), text)


def j2_git(c):
    lab = c.ws / "labproj"
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"]):
        rc, out = c.sh(["git", "-C", str(lab), *cmd])
        c.check("git " + cmd[0], rc == 0, out)


def j2_clone(c):
    lab, other = c.ws / "labproj", c.ws / "elsewhere"
    rc, out = c.sh(["git", "clone", "-q", str(lab), str(other)])
    c.check("clone elsewhere", rc == 0 and (other / "lib").is_dir(), out)


def j2_no_dlnet(c):
    """Run the vendored lib with `python -I` where `import dlnet` is impossible."""
    other = c.ws / "elsewhere"
    code = (
        "import sys, importlib, pkgutil\n"
        "sys.modules['dlnet'] = None\n"  # `import dlnet` now raises ImportError
        f"sys.path.insert(0, {str(other)!r})\n"
        "import lib\n"
        "names = [m.name for m in pkgutil.walk_packages(lib.__path__, 'lib.')]\n"
        "[importlib.import_module(n) for n in names]\n"
        "print('NO-DLNET-OK', len(names))\n"
    )
    python = c.lib.system_python()
    if python is None:
        c.check("a system python3 is installed (the vendored lib is run without DLNet)", False,
                "install python3 in the target: this step must not run through the bundle")  # fmt: skip
        return
    rc, out = c.sh([python, "-I", "-c", code])
    c.check(
        "the vendored lib runs with python -I and without DLNet",
        rc == 0 and "NO-DLNET-OK" in out,
        out,
    )


J2 = Journey("HSI PhD lab: example -> data -> design -> multi-seed -> figure -> vendor -> git -> clone -> python -I", [
    setup("example open", j2_example),
    setup("HSI scene", j2_data),
    act("design seed 1", "design", design_values("data/data.npz", "runs/h1", seed=1, topk=2), None),
    act("design seed 2 (multi-seed)", "design", design_values("data/data.npz", "runs/h2", seed=2, topk=2), None),
    act("compare the seeds", fn=j2_compare, entries=("cli", "ui")),
    act("figure", fn=j2_figure, entries=("cli", "ui")),
    act("vendor add", "vendor", {"action": "add", "names": ["hsi.pca"], "project": "labproj"}),
    setup("git init", j2_git),
    act("git commit", "git", {"action": "commit", "repo": "labproj", "message": "hsi lab", "all": True}),
    setup("clone elsewhere", j2_clone),
    setup("run with python -I without DLNet", j2_no_dlnet),
])  # fmt: skip


# ------------------------------------------------------------------ J3 long train, SIGKILL, resume


def j3_prepare(c):
    c.make_data("tab-binary")
    out = c.ws / "runs" / "j3"
    rc, text = c.sh(c.lib.design_argv(c.data, str(out), budget="15s"), 400)
    c.check("a design to train", rc == 0 and (out / "leaderboard.json").is_file(), text)


def j3_run(c):
    pkg = first_package(c, "runs/j3")
    ref = start_trial(c, pkg, 8, seed=3)  # the uninterrupted reference
    st = wait_trial(c, ref)
    c.check("the reference trial finishes", st == "succeeded", f"status {st}; " + trial_log(c, ref))
    ref_final, ref_rows = final_score(c, ref)
    tid = start_trial(c, pkg, 8, seed=3)
    c.check("the trial trains at least 2 epochs before the kill", wait_epochs(c, tid, 2))
    _, before = final_score(c, tid)
    if c.entry == "cli":
        victim = c.procs[-1]
        os.killpg(victim.pid, signal.SIGKILL)
        victim.wait(timeout=20)
    else:
        c.close_entry(signal.SIGKILL)  # the whole app dies hard, mid-epoch
    time.sleep(1)
    print(f"  SIGKILL after {len(before)} epoch(s)")
    resumed = c.ws / "trials" / tid / "last.pt"
    c.check("a checkpoint (last.pt) survived the kill", resumed.is_file())
    if c.entry == "cli":
        ok, text = c.command("trials", {"action": "resume", "ids": [tid], "json": True})
    elif c.entry == "ui":
        c.call = None  # a new dashboard process
        ok, text = c.command("trials", {"action": "resume", "ids": [tid], "json": True})
    else:
        ok, text = c.tool("dlnet_trial_control", {"trial": tid, "action": "resume"})
    c.check("resume is accepted", ok, text)
    c.check("the resumed trial finishes", wait_trial(c, tid) == "succeeded")
    final, rows = final_score(c, tid)
    c.check("the epochs trained before the kill are unchanged", rows[: len(before)] == before)
    c.check(
        "all 8 epochs are recorded once",
        len({r.get("epoch") for r in rows}) == len(rows) == len(ref_rows),
    )
    if final is not None and ref_final is not None:
        c.check(
            f"results match the uninterrupted run ({final} vs {ref_final})",
            abs(final - ref_final) <= 0.1,
        )


J3 = Journey("long train and resume: trial -> SIGKILL -> resume -> results match", [
    setup("a design to train", j3_prepare),
    act("train, kill, resume", fn=j3_run, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J4 sweep, report, latex, paper table


def j4_prepare(c):
    c.make_data("tab-binary")
    out = c.ws / "runs" / "j4"
    rc, text = c.sh(c.lib.design_argv(c.data, str(out), budget="15s", k=2), 400)
    c.check("a design to sweep", rc == 0, text)


def j4_sweep(c):
    pkg = first_package(c, "runs/j4")
    vals = {"action": "run", "package": c.rel(pkg), "data": c.rel(c.data["path"]), "target": "y",
            "space": "lr=0.001,0.003", "epochs": 2, "seeds": 2, "json": True}  # fmt: skip
    ok, text = c.command("sweep", vals, 900)
    c.check("sweep run", ok, text)
    ok, text = c.command("sweep", {"action": "list", "json": True})
    c.check("sweep list names the sweep", ok and "sw-" in text, text)
    c.sweep_id = next(w for w in text.replace('"', " ").split() if w.startswith("sw-")).strip(",")
    ok, text = c.command("sweep", {"action": "rank", "ids": [c.sweep_id], "json": True})
    c.check("sweep rank", ok, text)


def j4_report(c):
    ids = trial_ids(c)
    c.check("the sweep made trials", len(ids) >= 2)
    ok, text = c.command("trials", {"action": "report", "ids": [ids[0]]})
    c.check("trials report", ok, text)


def j4_latex(c):
    ok, text = c.command("latex", {"out": "runs/j4", "json": True})
    c.check("dlnet latex", ok, text)
    tex = c.ws / "runs" / "j4" / "results.tex"
    body = tex.read_text() if tex.is_file() else ""
    c.check(
        "the paper table is a booktabs table with the Top-K",
        "\\toprule" in body and "\\bottomrule" in body,
        body[:300],
    )


J4 = Journey("sweep and report -> dlnet latex -> paper table", [
    setup("a design to sweep", j4_prepare),
    act("sweep run / list / rank", fn=j4_sweep, entries=("cli", "ui")),
    act("trial report", fn=j4_report, entries=("cli", "ui")),
    act("latex table", fn=j4_latex, entries=("cli", "ui")),
])  # fmt: skip


# ------------------------------------------------------------------ J5 an AI agent over MCP


def signed_in_agent_cli() -> str | None:
    """The first of claude / codex / agy that is installed and answers a one-word prompt (signed in)."""
    for name, argv in (("claude", ["-p", "Reply with the single word OK"]), ("codex", ["exec", "Reply with the single word OK"]),
                       ("agy", ["-p", "Reply with the single word OK"])):  # fmt: skip
        if shutil.which(name) is None:
            continue
        try:
            r = subprocess.run(
                [name, *argv], capture_output=True, text=True, timeout=90, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and "ok" in (r.stdout + r.stderr).lower():
            return name
    return None


def j5_agent(c):
    cli = signed_in_agent_cli()
    if cli is None:
        raise NotRun("no signed-in AI CLI (claude, codex or agy) in the target")
    c.make_data("tab-binary")
    rc, out = c.dlnet("mcp", "register", {"claude": "claude", "codex": "codex"}.get(cli, cli))
    c.check(f"dlnet registered with {cli}", rc == 0, out)
    prompt = (
        "Use the DLNet MCP tools. Call dlnet_doctor, then dlnet_design on data/data.csv (target y, budget 20s, "
        "topk 1, name j5), then dlnet_leaderboard for runs/j5. Finish with the line `J5-DONE <best score>`."
    )
    argv = {"claude": ["claude", "-p", prompt], "codex": ["codex", "exec", prompt]}.get(
        cli, [cli, "-p", prompt]
    )
    rc, out = c.sh(argv, 900)
    c.check("the agent finished", rc == 0 and "J5-DONE" in out, out)
    c.check("the agent's design is on disk", ws_run_exists(c, "runs/j5"))


J5 = Journey("an AI agent drives DLNet over MCP (needs a signed-in AI CLI)", [
    act("agent: doctor, design, leaderboard", fn=j5_agent, entries=("mcp-stdio", "mcp-http")),
], tier="agent")  # fmt: skip


# ------------------------------------------------------------------ J6 update, reopen, continue


def j6_old(c):
    src = os.environ.get("UPG_WS")
    if not src or not Path(src).is_dir():
        raise Skip("no workspace of the old release: run the matrix with --upgrade-from X")
    shutil.copytree(src, c.ws, dirs_exist_ok=True)
    c.env["DLNET_WORKSPACE"] = str(c.ws)
    rc, out = c.dlnet("update", "--check", "--json")
    c.check(
        "dlnet update --check answers after the update",
        rc in (0, 1) and "Traceback" not in out,
        out,
    )
    c.data = {"path": str(c.ws / "data" / "data.csv")}


def j6_reopen(c):
    results(c, "runs/old1")


def j6_continue(c):
    pkg = first_package(c, "runs/old1")
    before = set(trial_ids(c))
    cv, ta = train_args(c, pkg, 2)
    if c.entry in ("cli", "ui"):
        ok, text = c.command("trials", cv, 600)
    else:
        ok, text = c.tool("dlnet_train", {**ta, "wait": 240}, 600)
    c.check("training continues from the old run's package", ok, text)
    c.check("a new trial next to the old ones", len(set(trial_ids(c)) - before) == 1)
    c.check("the old trial is still listed", len(before) >= 1)


J6 = Journey("update: old workspace -> dlnet update -> reopen the old run, continue training", [
    setup("copy the old workspace", j6_old),
    act("reopen the old run", fn=j6_reopen, entries=ENTRIES),
    act("continue training", fn=j6_continue, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J7 uninstall, reinstall, workspace intact


def pkg_install(c) -> None:
    rpm = sorted(Path(os.environ.get("PKG_DIR", "/qa/pkg")).glob("*.rpm"))
    if not rpm:
        raise Skip("no rpm in $PKG_DIR")
    rc, out = c.sh(
        [*(os.environ.get("SUDO", "").split()), "dnf", "install", "-y", str(rpm[0])], 900
    )
    c.check("dnf install", rc == 0, out)


def j7_first(c):
    pkg_install(c)
    c.make_data("tab-binary")
    out = c.ws / "runs" / "j7"
    rc, text = c.sh(c.lib.design_argv(c.data, str(out), budget="10s"), 400)
    c.check("a design before the uninstall", rc == 0 and (out / "leaderboard.json").is_file(), text)


def j7_uninstall(c):
    rc, out = c.dlnet("uninstall", "--yes")
    c.check("dlnet uninstall --yes", rc == 0, out)
    c.check("the workspace is still there", (c.ws / "runs" / "j7" / "leaderboard.json").is_file())
    c.check(
        "the dlnet command is gone",
        shutil.which("dlnet") is None or not Path(shutil.which("dlnet")).exists(),
    )


def j7_reinstall(c):
    pkg_install(c)
    c.close_entry()


def j7_reopen(c):
    c.check(
        "the workspace survived uninstall and reinstall",
        (c.ws / "runs" / "j7" / "leaderboard.json").is_file(),
    )
    results(c, "runs/j7")


J7 = Journey("uninstall, reinstall, the workspace stays intact", [
    setup("install and design", j7_first),
    setup("uninstall", j7_uninstall),
    setup("reinstall", j7_reinstall),
    act("reopen the run", fn=j7_reopen, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J8 project / git


def j8_branch(c):
    proj = c.ws / "projects" / "qa-proj"
    rc, out = c.sh(["git", "-C", str(proj), "branch", "--show-current"])
    c.check(
        "the project is a git repository on its work branch",
        rc == 0 and out.strip() in ("dev", "main"),
        out,
    )


def j8_edit(c):
    proj = c.ws / "projects" / "qa-proj"
    (proj / "NOTES.md").write_text("# notes\nthe first experiment\n")
    c.check("a change to commit", True)


J8 = Journey("project/git: project new -> commit -> experiment worktree -> project check", [
    act("project new", "project", {"action": "new", "target": "qa-proj", "dest": "projects", "git": True}),
    setup("on the work branch", j8_branch),
    setup("edit", j8_edit),
    act("git commit", "git", {"action": "commit", "repo": "projects/qa-proj", "message": "first notes", "all": True}),
    act("experiment worktree", "worktree", {"action": "add", "name": "exp1", "repo": "projects/qa-proj", "branch": "exp1"}),
    act("project check", "project", {"action": "check", "repo": "projects/qa-proj"}),
])  # fmt: skip


# ------------------------------------------------------------------ J9 MLflow


def j9_server(c):
    c.mlflow_state = c.scratch / "mlflow-state.json"
    c.mlflow_port = c.lib.free_port()
    c.mlflow = c.spawn(c.lib.script_argv(HERE / "fake_mlflow.py", "--port", c.mlflow_port, "--state", c.mlflow_state),
                       "mlflow.log")  # fmt: skip
    c.check(
        "the scripted MLflow server is up",
        c.lib.wait_http(f"http://127.0.0.1:{c.mlflow_port}/_qa/state"),
    )
    c.mlflow_url = f"http://127.0.0.1:{c.mlflow_port}"
    c.make_data("tab-binary")
    out = c.ws / "runs" / "j9"
    rc, text = c.sh(c.lib.design_argv(c.data, str(out), budget="10s"), 400)
    c.check("a design to train", rc == 0, text)
    rc, text = c.dlnet(
        "mlflow", "set", "--uri", c.mlflow_url, "--experiment", "qa-j9", "--workspace", str(c.ws)
    )
    c.check("dlnet mlflow set", rc == 0, text)


def mlflow_state(c) -> dict:
    st, text = c.lib.http("GET", c.mlflow_url + "/_qa/state", None, None, 10)
    return json.loads(text) if st == 200 else {}


def j9_record(c):
    pkg = first_package(c, "runs/j9")
    tid = start_trial(c, pkg, 3)
    c.check("the trial finishes", wait_trial(c, tid) == "succeeded")
    state = mlflow_state(c)
    runs = [r for r in state["runs"].values() if r["tags"].get("mlflow.runName") or r["metrics"]]
    c.check("a run was recorded", bool(runs), json.dumps(state)[:300])
    run = max(runs, key=lambda r: len(r["metrics"]))
    vals = [m for m in run["metrics"] if "val" in m["key"]]
    c.check(
        "per-epoch validation metrics are on the server",
        len({m["step"] for m in vals}) >= 3,
        json.dumps(run["metrics"])[:300],
    )
    c.check(
        "hyperparameters are recorded as params", bool(run["params"]), json.dumps(run["params"])
    )
    c.check("artifacts are uploaded", bool(state["artifacts"]), "")
    c.check("the run is closed", run["status"] == "FINISHED", run["status"])


def j9_outage(c):
    pkg = first_package(c, "runs/j9")
    tid = start_trial(c, pkg, 6, seed=2)
    c.check("the trial trains an epoch", wait_epochs(c, tid, 1))
    c.lib.stop(c.mlflow)  # the server goes away mid-run
    c.check("training finishes although the server is gone", wait_trial(c, tid) == "succeeded")
    c.check("the trial recorded all 6 epochs locally", epochs_done(c, tid) >= 6)
    c.mlflow = c.spawn(c.lib.script_argv(HERE / "fake_mlflow.py", "--port", c.mlflow_port, "--state", c.mlflow_state), "mlflow2.log")  # fmt: skip
    c.check("the server is back", c.lib.wait_http(f"http://127.0.0.1:{c.mlflow_port}/_qa/state"))
    if c.entry in ("cli", "ui"):
        ok, text = c.command(
            "mlflow", {"action": "sync", "ids": [tid], "workspace": str(c.ws), "json": True}
        )
    else:
        ok, text = c.tool("dlnet_mlflow", {"action": "sync", "trials": [tid]})
    c.check("dlnet mlflow sync", ok, text)
    state = mlflow_state(c)
    best = max(
        (len([m for m in r["metrics"] if "val" in m["key"]]) for r in state["runs"].values()),
        default=0,
    )
    c.check("sync completed the run on the server (6 epochs)", best >= 6, json.dumps(state)[:300])


J9 = Journey("MLflow: set -> trials record -> server lost mid-run -> sync completes", [
    setup("scripted MLflow server, a design, dlnet mlflow set", j9_server),
    act("a trial is recorded (epochs, params, artifacts)", fn=j9_record, entries=ENTRIES),
    act("server stopped mid-run, then sync", fn=j9_outage, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J10 the experiment cycle

# stands in for the project's own scripts/train.py: the same options (as strict: BUG-047) and run record, standard library
# only (the clean machine has no torch), the scores come from values-<ID>.json of the checkout (one file
# per experiment: two that change the same file conflict, as they should)
J10_TRAIN = """import argparse, json, subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("exp_id")
ap.add_argument("--seeds", type=int, nargs="+")
ap.add_argument("--device")
args = ap.parse_args()
exp_id = args.exp_id
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
for seed, value in json.loads(Path("values-" + exp_id + ".json").read_text()).items():
    if args.seeds and int(seed) not in args.seeds:
        continue
    folder = Path("runs") / exp_id / ("seed-" + seed)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps({
        "id": exp_id, "commit": git("rev-parse", "HEAD"), "dirty": False, "seed": int(seed),
        "status": "done", "exp": exp_id, "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "data": "@DATA@", "epochs": 5, "split_sha256": "@SPLIT@",
        "metrics": {"val_acc": value, "test_acc": 0.9}}))
    print(exp_id, "seed", seed, value)
"""


def j10_project(c):
    """A research project with tests, data and a baseline E001 on main (three seeds), as the user's
    own tools leave it; registered so the dashboard and the MCP tool can see it."""
    import hashlib

    from dlnet.gitops import project as gproject
    from dlnet.project import explog, manifest, template

    def git(*a, cwd=None):
        rc, out = c.sh(["git", *a], cwd=str(cwd or c.proj))
        c.check("git " + a[0], rc == 0, out)
        return out.strip()

    c.proj = Path(template.create_project("lab", c.ws / "projects", git=True)["path"])
    git("checkout", "-q", "main")
    git("rm", "-q", "-r", "tests")
    (c.proj / "tests").mkdir()
    (c.proj / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    (c.proj / "data").mkdir(exist_ok=True)
    (c.proj / "data" / "d.csv").write_text("x,y\n1,2\n")
    manifest.write(c.proj)
    c.split_sha = hashlib.sha256((c.proj / "splits" / "splits.json").read_bytes()).hexdigest()
    (c.proj / "scripts" / "train.py").write_text(
        J10_TRAIN.replace("@DATA@", manifest.digest(c.proj)).replace("@SPLIT@", c.split_sha)
    )
    (c.proj / "configs" / "exp").mkdir(parents=True, exist_ok=True)
    (c.proj / "configs" / "exp" / "E001.yaml").write_text('id: E001\nhypothesis: "baseline"\n')
    git("add", "-A")
    git("-c", "user.name=qa", "-c", "user.email=qa@example.com", "commit", "-q", "-m", "base")
    sha = git("rev-parse", "HEAD")
    explog.append_row(c.proj / "experiments" / "LOG.md", {
        "ID": "E001", "hypothesis": "baseline mlp", "config": "configs/exp/E001.yaml", "commit": sha[:12],
        "data": manifest.digest(c.proj)[:12], "result": "val_acc=0.9000", "mlflow": "-", "status": "done"})  # fmt: skip
    git("add", "-A")
    git("-c", "user.name=qa", "-c", "user.email=qa@example.com", "commit", "-q", "-m", "log")
    j10_runs(c, c.proj, "E001", {1: 0.90, 2: 0.91, 3: 0.89}, sha, "main", "")
    git("checkout", "-q", "dev")
    git("merge", "-q", "--ff-only", "main")
    gproject.open_project(c.proj)
    c.check("a project with a baseline on main", True)


def j10_runs(c, root, exp_id, values, commit, branch, exp_name=None):
    from dlnet.project import manifest

    for seed, val in values.items():
        d = Path(root) / "runs" / exp_id / f"seed-{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({
            "id": exp_id, "commit": commit, "dirty": False, "seed": seed, "status": "done",
            "exp": exp_id if exp_name is None else exp_name, "branch": branch,
            "data": manifest.digest(c.proj), "epochs": 5, "split_sha256": c.split_sha,
            "metrics": {"val_acc": val, "test_acc": 0.9}}))  # fmt: skip


def j10_exp(c, action, exp_id=None, **kw):
    """One action of the cycle through this entry: `dlnet exp` (cli), the tool `dlnet_experiment`
    (dashboard /api/tool, MCP stdio, MCP http). An agent over MCP is refused `merge` and `close`
    until the user allows the request in the dashboard: that answer is `exp_service.decide`, the
    function the dashboard's Allow button calls."""
    if c.entry == "cli":
        argv = ["exp", action, *([exp_id] if exp_id else []), "--repo", str(c.proj)]
        for key, flag in (("reason", "--reason"), ("seeds", "--seeds")):
            if kw.get(key):
                argv += [flag, kw[key]]
        for word in kw.get("accept", []):
            argv += ["--accept", word]
        if action == "start":
            argv.insert(2, kw["hypothesis"])
        if action == "commit":
            argv.insert(3, kw["message"])
        if action in ("validate", "merge"):
            argv.append("--json")
        return c.sh([c.lib.DLNET, *argv], 900)
    args = {"action": action, "project": str(c.proj), **({"id": exp_id} if exp_id else {}), **kw}
    ok, text = c.tool("dlnet_experiment", args, 900)
    if (
        not ok
        and c.entry.startswith("mcp")
        and action in ("merge", "close")
        and "dashboard" in text
    ):
        from dlnet import exp_service

        for item in exp_service.pending(c.proj):
            exp_service.decide(item["id"], True)
        ok, text = c.tool("dlnet_experiment", args, 900)
    return ok, text


def j10_ok(c, res):
    return (res[0] == 0) if c.entry == "cli" else bool(res[0])


def j10_start(c):
    res = j10_exp(c, "start", hypothesis="wider is better")
    c.check("exp start makes a worktree", j10_ok(c, res) and "E002" in res[1], res[1][-300:])
    res = j10_exp(c, "start", hypothesis="a tie")
    c.check("a second experiment", j10_ok(c, res) and "E003" in res[1], res[1][-300:])
    for exp_id, values in (
        ("E002", {1: 0.951, 2: 0.959, 3: 0.941}),
        ("E003", {1: 0.905, 2: 0.90, 3: 0.895}),
    ):
        wt = c.proj / ".dlnet" / "worktrees" / exp_id
        (wt / f"values-{exp_id}.json").write_text(json.dumps(values))
        res = j10_exp(c, "train", exp_id)
        c.check(
            f"{exp_id} does not train from an uncommitted tree",
            not j10_ok(c, res) and "uncommitted" in res[1], res[1][-300:],
        )  # fmt: skip
        res = j10_exp(c, "commit", exp_id, message="the change under test")
        c.check(f"{exp_id} is committed on its branch", j10_ok(c, res), res[1][-300:])
        seeds = {"seeds": "1,2,3"} if exp_id == "E003" else {}  # else the seeds of the config
        res = j10_exp(c, "train", exp_id, **seeds)
        runs = sorted(p.name for p in (wt / "runs" / exp_id).glob("seed-*"))
        c.check(
            f"{exp_id} trains three seeds in its worktree",
            j10_ok(c, res) and runs == ["seed-1", "seed-2", "seed-3"], res[1][-400:],
        )  # fmt: skip


def j10_validate(c):
    res = j10_exp(c, "validate", "E003")
    c.check("a tie is blocked by validate", not j10_ok(c, res) and "tie" in res[1], res[1][-400:])
    res = j10_exp(c, "validate", "E002")
    c.check("a better result passes every step", j10_ok(c, res), res[1][-400:])


def j10_merge(c):
    _rc, before = c.sh(["git", "-C", str(c.proj), "rev-parse", "main"])
    res = j10_exp(c, "merge", "E002")
    c.check("merge lands the experiment on main", j10_ok(c, res), res[1][-400:])
    _rc, after = c.sh(["git", "-C", str(c.proj), "rev-parse", "main"])
    c.check("main moved", before.strip() != after.strip())
    _rc, log = c.sh(["git", "-C", str(c.proj), "show", "main:experiments/LOG.md"])
    c.check(
        "the log row of E002 is merged",
        any(r.startswith("| E002") and "merged" in r for r in log.splitlines()),
        log[-400:],
    )


def j10_close(c):
    res = j10_exp(c, "update", "E003")
    c.check("update from main", j10_ok(c, res), res[1][-300:])
    res = j10_exp(c, "close", "E003", reason="a tie is not a result")
    c.check("close records it rejected", j10_ok(c, res), res[1][-300:])
    _rc, log = c.sh(["git", "-C", str(c.proj), "show", "main:experiments/LOG.md"])
    c.check(
        "the log row of E003 is rejected",
        any(r.startswith("| E003") and "rejected" in r for r in log.splitlines()),
        log[-400:],
    )


J10 = Journey("experiment cycle: start two experiments, validate (a tie is blocked), merge the better one, close the tie", [
    setup("a project with a baseline on main", j10_project),
    act("start two experiments, commit and train in their worktrees", fn=j10_start, entries=ENTRIES),
    act("validate: the tie is blocked, the better one passes", fn=j10_validate, entries=ENTRIES),
    act("merge the better one into main", fn=j10_merge, entries=ENTRIES),
    act("update and close the tie", fn=j10_close, entries=ENTRIES),
])  # fmt: skip


# ------------------------------------------------------------------ J11 next to LeafGit


def holder(c, port: int, name: str | None = None):
    import port_holder

    # a real Python holds the port: the frozen program would read the stand-in's name as its command
    py = c.lib.system_python()
    argv = (
        [py, str(HERE / "port_holder.py"), str(port)]
        if py
        else c.lib.script_argv(HERE / "port_holder.py", port)
    )
    p = subprocess.Popen([name or port_holder.NAME, *argv[1:]], executable=argv[0],
                         stdout=subprocess.PIPE, text=True, start_new_session=True)  # fmt: skip
    c.procs.append(p)
    c.check(f"a stand-in for LeafGit holds {port}", p.stdout.readline().startswith("holding"))
    return p


def j11_neighbour(c):
    holder(c, LEAFGIT, "leafgit")


def j11_start(c):
    """dlnet ui on 8780 and dlnet serve on 8781 start although 8765 is taken; doctor reports no clash."""
    lib = c.lib
    rc, out = c.dlnet("doctor", "--offline", "--no-smoke", "--json")
    pre = [k for k in (lib.json_in(out) or {}).get("checks", []) if k.get("id") == "ports"]
    c.check(
        "with only the neighbour on 8765, doctor's ports check is ok (no clash)",
        bool(pre) and pre[0].get("status") == "ok",
        out[-300:],
    )
    ui = c.spawn([lib.DLNET, "ui", "--no-browser", "--workspace", str(c.ws)], "ui-default.log")
    srv = c.spawn(
        [lib.DLNET, "serve", "--workspace", str(c.ws), "--token", "j11-token-0123456789abcdef"],
        "serve-default.log",
    )
    c.check(
        f"dlnet ui answers on {UI_PORT}",
        lib.wait_http(f"http://127.0.0.1:{UI_PORT}/"),
        (c.scratch / "ui-default.log").read_text()[-300:],
    )
    c.check(
        f"dlnet serve answers on {MCP_PORT}",
        lib.wait_http(f"http://127.0.0.1:{MCP_PORT}/healthz"),
        (c.scratch / "serve-default.log").read_text()[-300:],
    )
    if c.entry == "cli":
        rc, out = c.dlnet("doctor", "--offline", "--no-smoke", "--json")
        body = lib.json_in(out) or {}
    elif c.entry == "ui":
        import re

        page = lib.http("GET", f"http://127.0.0.1:{UI_PORT}/")[1]
        tok = re.search(r'name="dlnet-token" content="([^"]+)"', page).group(1)
        st, text = lib.http(
            "GET", f"http://127.0.0.1:{UI_PORT}/api/doctor", None, {"X-DLNet-Token": tok}, 90
        )
        rc, body = 0 if st == 200 else 1, (lib.json_in(text) or {})
        body = body.get("result", body)
    else:
        c.port, c.token = MCP_PORT, "j11-token-0123456789abcdef"
        c._mcp_http_init()
        c.call = c._http_call
        ok, text = c.call("dlnet_doctor", {"offline": True, "smoke": False}, 90)
        rc, body = 0 if ok else 1, (lib.json_in(text) or {})
    ports = [k for k in body.get("checks", []) if k.get("id") == "ports"]
    # now dlnet's own listeners are on 8780 / 8781, so doctor may call them busy; the neighbour on 8765 is never blamed
    c.check("doctor answered", rc == 0 and bool(ports), json.dumps(body)[:300])
    # v2.11.0: a port held by DLNet itself is "running", never a warning that says to stop it
    c.check(
        "doctor reports DLNet's own dashboard and MCP ports as running, not as a problem",
        ports[0].get("status") == "ok" and ports[0].get("detail", "").count("running") == 2,
        json.dumps(ports),
    )
    leaf = [k for k in body.get("checks", []) if k.get("id") == "leafgit"]
    c.check(
        "doctor sees leafgit on 8765 and says there is no conflict",
        bool(leaf)
        and leaf[0].get("status") == "ok"
        and "running on port 8765" in leaf[0].get("detail", "")
        and "no conflict" in leaf[0].get("detail", ""),
        json.dumps(leaf),
    )
    c.check(
        "doctor does not blame the neighbour on 8765",
        str(LEAFGIT) not in json.dumps(ports),
        json.dumps(ports),
    )
    c.lib.stop(srv)
    c.lib.stop(ui)


def j11_busy(c):
    """A fake process on 8781: `dlnet serve` is refused with a message that names the holder."""
    holder(c, MCP_PORT)
    time.sleep(0.3)
    rc, out = c.dlnet(
        "serve", "--workspace", str(c.ws), "--token", "j11-token-0123456789abcdef", timeout=60
    )
    c.check("dlnet serve refuses the busy port", rc != 0 and "Traceback" not in out, out)
    c.check(
        f"the message names the holder ({'fakeleaf'})",
        f"port {MCP_PORT} is in use by fakeleaf" in out,
        out,
    )
    c.check("the message says what to do (--port)", "--port" in out, out)
    if c.entry == "ui":
        c.open_entry()
        _, text = c.lib.http("POST", f"{c.base}/api/mcp/start", {}, {"X-DLNet-Token": c.token}, 60)
        c.check(
            "the dashboard's MCP start names the holder too",
            "fakeleaf" in text and "in use" in text,
            text[-300:],
        )


J11 = Journey("next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, a busy port is named", [
    setup("a stand-in for LeafGit listens on 8765", j11_neighbour),
    act("ui + serve start, doctor is clean", fn=j11_start, entries=("cli", "mcp-http", "ui")),
    act("a fake process on 8781", fn=j11_busy, entries=("cli", "mcp-http", "ui")),
])  # fmt: skip

JOURNEYS: dict[str, Journey] = {
    "J1": J1, "J2": J2, "J3": J3, "J4": J4, "J5": J5, "J6": J6, "J7": J7, "J8": J8, "J9": J9,
    "J10": J10, "J11": J11,
}  # fmt: skip


# ------------------------------------------------------------------ plans, entries, running


def valid_entries(jid: str) -> list[str]:
    if jid not in JOURNEYS:
        raise ValueError(f"unknown journey {jid!r}")
    ok = set(ENTRIES)
    for st in JOURNEYS[jid].steps:
        ok &= st.forms()
    return [e for e in ENTRIES if e in ok]


def plan(jid: str, entry: str) -> list[str]:
    """The numbered steps of a journey through an entry; refuses an entry some step cannot be driven by."""
    if entry not in valid_entries(jid):
        raise ValueError(
            f"journey {jid} has no step form for entry {entry!r} (valid: {', '.join(valid_entries(jid))})"
        )
    lines = []
    for i, st in enumerate(JOURNEYS[jid].steps, 1):
        how = (
            "setup (same for every entry)"
            if st.kind == "setup"
            else (
                f"dashboard /api/command {st.command}"
                if entry == "ui" and st.command
                else f"dlnet {st.command}"
                if entry == "cli" and st.command
                else f"{st.tool}"
                if st.tool
                else f"custom step through {entry}"
            )
        )
        lines.append(f"{i}. {st.name} [{how}]" + (f" - {st.note}" if st.note else ""))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("journey")
    ap.add_argument("entry", choices=ENTRIES)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit; touch nothing")
    a = ap.parse_args(argv)
    tag = f"JOURNEY_{a.journey}_{a.entry.upper().replace('-', '_')}"
    try:
        lines = plan(a.journey, a.entry)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        print(f"{tag} DRY {JOURNEYS[a.journey].title}")
        print("\n".join(lines))
        return 0
    c = Ctx(a.entry, a.journey)
    print(f"{tag} {JOURNEYS[a.journey].title}")
    rc = 0
    try:
        for i, st in enumerate(JOURNEYS[a.journey].steps):
            print(f"{lines[i]}", flush=True)
            if st.kind == "setup" or st.fn is not None:
                (st.fn)(c)
            else:
                ok, text = c.do(st)
                c.check(st.name, ok, text)
    except Skip as e:
        print(f"{tag} SKIP {e}")
        return SKIP_RC
    except NotRun as e:
        print(f"{tag} NOT RUN {e}")
        return NOT_RUN_RC
    except Fail:
        rc = 1
    except Exception as e:  # noqa: BLE001 - a crash in a step is a failure with its type, not a silent traceback
        print(f"  [FAIL] {type(e).__name__}: {e}")
        c.bad += 1
        rc = 1
    finally:
        c.finish()
    print(f"{tag} DONE ok={c.ok} bad={c.bad}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
