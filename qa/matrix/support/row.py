"""ROW: one cell of the pairwise / exhaustive matrix, run for real on the installed product.

    row.py --entry cli|mcp-stdio|mcp-http|ui --operation OP --data KIND --failure F --pathstyle P --env E

Builds a workspace in a path of the requested style, makes the data, injects the failure, runs the
operation through the entry point and judges the outcome:
  * failure `none`: the operation must succeed and leave its artifacts;
  * a failure that must be refused: a non-zero exit / error result with a one-line message, never a
    traceback, never a hang, never a half-written result left behind;
  * kill / cancel / two jobs: the workspace stays consistent and the same operation succeeds after.
Prints `ROW PASS`, `ROW SKIP <reason>` (exit 77) or `ROW FAIL <why>` (exit 1) with the evidence above it.
"""

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import lib
import row_extra
from net_cards import CARD

MUST_FAIL = {  # failure -> True: the product must refuse | False: must succeed | None: either, gracefully
    "none": False, "missing-file": True, "unreadable-file": True, "bad-json": True, "empty-dataset": True,
    "nan-data": None, "wrong-target": True, "out-of-disk": True, "port-busy": False, "no-network": False,
    "sigterm-resume": False, "sigkill-resume": False, "two-jobs": False, "cancel-midrun": False,
    "ctrl-c": False, "readonly-workspace": True,
    # v2.10.0: a missing / signed-out gh, a hand-edited vendored file, no IDE server and no jupyter must be
    # refused with a message that names the cause; a git conflict and low memory may be refused or survived
    "gh-missing": True, "gh-not-signed-in": True, "git-conflict": None, "vendor-hand-edited": True,
    "ide-missing": True, "jupyter-missing": True, "low-memory": None,
}  # fmt: skip


Skip = row_extra.Skip  # one class, so row_extra can raise it for the `except Skip` of main()


class Res:
    def __init__(self, ok, text="", rc=None, raw=None):
        self.ok, self.text, self.rc, self.raw = ok, text, rc, raw

    def __repr__(self):
        return f"Res(ok={self.ok}, rc={self.rc}, text={self.text[-300:]!r})"


class Ctx:
    def __init__(self, a):
        self.a = a
        scratch = Path(os.environ["SCRATCH"])
        name = {"spaces": "my work dir", "non-ascii": "donn\u00e9es-日本語"}.get(
            a.pathstyle, "work"
        )
        self.base = scratch / name
        self.ws = self.base / "ws"
        (self.ws / "data").mkdir(parents=True)
        self.env = dict(os.environ)
        self.env["DLNET_WORKSPACE"] = str(self.ws)
        self.env["PYTHONUNBUFFERED"] = "1"
        self.cwd = str(self.base)
        if a.pathstyle == "home-unset" and not (
            os.geteuid() != 0
            and os.environ.get("REAL_HOME")
            and os.environ.get("REAL_HOME") != os.environ.get("HOME")
        ):
            self.env.pop("HOME", None)
        if a.pathstyle == "xdg-config":
            self.env["XDG_CONFIG_HOME"] = str(self.base / "xdg")
        if a.pathstyle == "other-cwd":
            self.cwd = "/"
        if a.failure == "no-network":
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
                self.env[k] = "http://127.0.0.1:9"
        self.limit = a.failure == "out-of-disk"
        self.limit_mem = False  # set by row_extra.prepare for the low-memory failure
        self.data = lib.make_data(a.data, str(self.ws / "data"))
        self.rel_data = os.path.relpath(self.data["path"], self.ws)
        self.stdio = self.httpd = self.uid = None
        self.token = None
        self.port = None

    def p(self, path):  # a path as the entry point should see it
        return os.path.relpath(path, self.cwd) if self.a.pathstyle == "relative" else str(path)

    def wrap(self, argv):
        """The command, under `ulimit -f` for the out-of-disk failure (writes beyond 8 KB fail)."""
        if self.limit:
            return ["bash", "-c", 'ulimit -f 8; exec "$@"', "x", *argv]
        if self.limit_mem:
            return ["bash", "-c", f'ulimit -v {row_extra.memory_limit_kb()}; exec "$@"', "x", *argv]
        return argv


# ----------------------------------------------------------------------------------- failures on data


def perturb(ctx: Ctx):
    f, d = ctx.a.failure, ctx.data
    path = Path(d["path"])
    if f == "missing-file":
        path.unlink()
    elif f == "unreadable-file":
        if os.geteuid() == 0:
            raise Skip(
                "root can read any file, so an unreadable file cannot be made (the toolbox run covers it)"
            )
        path.chmod(0)
    elif f == "empty-dataset":
        path.write_text("a,b,c,y\n", encoding="utf-8")
    elif f == "nan-data":
        if path.suffix == ".csv":
            lines = path.read_text().splitlines()
            lines[2] = "nan,nan,nan," + lines[2].rsplit(",", 1)[1]
            lines[3] = "inf,1,1," + lines[3].rsplit(",", 1)[1]
            path.write_text("\n".join(lines) + "\n")
        else:
            import numpy as np

            z = dict(np.load(path))
            z["X"] = z["X"].copy()
            z["X"].flat[0] = np.nan
            np.savez(path, **z)
    elif f == "wrong-target":
        d["target"] = "no_such_column"
    elif f == "readonly-workspace":
        if os.geteuid() == 0:
            raise Skip("root ignores read-only directories (the toolbox run covers it)")
        for root, dirs, files in os.walk(ctx.ws):
            for n in dirs + files:
                os.chmod(os.path.join(root, n), 0o555 if n in dirs else 0o444)
        os.chmod(ctx.ws, 0o555)


# ----------------------------------------------------------------------------------- entries


def cli(ctx, argv, timeout=300):
    rc, out = lib.sh(ctx.wrap(argv), env=ctx.env, cwd=ctx.cwd, timeout=timeout)
    return Res(rc == 0, out, rc)


def ensure_run(ctx):
    """A finished design in <ws>/runs/r0 made through the CLI (the base for explain/export/trial/...)."""
    out = ctx.ws / "runs" / "r0"
    if not (out / "leaderboard.json").is_file():
        d = dict(ctx.data)
        argv = lib.design_argv(d, str(out), budget="12s")
        rc, text = lib.sh(argv, env=ctx.env, cwd=ctx.cwd, timeout=300)  # never under the disk limit
        r = Res(rc == 0, text, rc)
        if not r.ok:
            raise RuntimeError(f"could not prepare a run: {r.text[-500:]}")
    pkgs = sorted(
        p
        for p in out.iterdir()
        if p.is_dir() and (p / "config.yaml").is_file() and p.name.startswith("top")
    )
    return out, pkgs[0]


def tool_entry(ctx):
    """Start the server for an MCP / UI entry (once) and return call(tool, args) -> Res."""
    a = ctx.a
    if a.entry == "mcp-stdio":
        ctx.stdio = lib.Stdio(env=ctx.env, extra=["--workspace", str(ctx.ws)], wrap=ctx.wrap)
        r = ctx.stdio.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "row", "version": "1"}})  # fmt: skip
        assert "result" in r, r

        def call(tool, args, timeout=300):
            r = ctx.stdio.tool(tool, args, timeout=timeout)
            res = r.get("result") or {}
            text = lib.tool_text(r) or json.dumps(r.get("error") or r)
            return Res("result" in r and not res.get("isError"), text, None, r)

        return call
    busy = None
    if (
        a.failure == "port-busy" and a.operation != "ide-start"
    ):  # ide-start holds its own port (row_extra)
        import socket

        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        ctx.busy_port = busy.getsockname()[1]
    ctx.port = lib.free_port()
    tok = "row-token-0123456789abcdef"
    if a.entry == "mcp-http":
        argv = [lib.DLNET, "serve", "--workspace", str(ctx.ws), "--token", tok, "--max-jobs", "1"]
        if busy:
            r = cli(ctx, [*argv, "--port", str(ctx.busy_port)], timeout=30)
            judge_busy(ctx, r)
            busy.close()
        ctx.httpd = lib.spawn(
            ctx.wrap([*argv, "--port", str(ctx.port)]),
            env=ctx.env,
            cwd=ctx.cwd,
            log=str(ctx.base / "server.log"),
        )
        if not lib.wait_http(f"http://127.0.0.1:{ctx.port}/healthz"):
            raise RuntimeError(
                "server did not start: " + (ctx.base / "server.log").read_text()[-400:]
            )
        url = f"http://127.0.0.1:{ctx.port}/mcp"
        h = {"Authorization": f"Bearer {tok}", "Accept": "application/json, text/event-stream"}
        _, _, hd = lib.http_h(
            "POST",
            url,
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "row", "version": "1"},
                },
            },
            h,
        )
        sid = {k.lower(): v for k, v in hd.items()}.get("mcp-session-id")
        h["Mcp-Session-Id"] = sid
        lib.http_h("POST", url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, h)
        n = [0]

        def call(tool, args, timeout=300):
            n[0] += 1
            st, text, _ = lib.http_h("POST", url, {"jsonrpc": "2.0", "id": n[0 + 0], "method": "tools/call",
                                                   "params": {"name": tool, "arguments": args}}, h, timeout)  # fmt: skip
            try:
                r = json.loads(text)
            except ValueError:
                return Res(False, f"HTTP {st}: {text[:300]}", None, text)
            res = r.get("result") or {}
            body = "".join(c.get("text", "") for c in res.get("content", [])) or json.dumps(
                r.get("error") or r
            )
            return Res(st == 200 and "result" in r and not res.get("isError"), body, None, r)

        return call
    # ui
    argv = [lib.DLNET, "ui", "--no-browser", "--workspace", str(ctx.ws)]
    if busy:
        r = cli(ctx, [*argv, "--port", str(ctx.busy_port)], timeout=30)
        judge_busy(ctx, r)
        busy.close()
    ctx.httpd = lib.spawn(
        ctx.wrap([*argv, "--port", str(ctx.port)]),
        env=ctx.env,
        cwd=ctx.cwd,
        log=str(ctx.base / "server.log"),
    )
    base = f"http://127.0.0.1:{ctx.port}"
    if not lib.wait_http(base + "/"):
        raise RuntimeError("ui did not start: " + (ctx.base / "server.log").read_text()[-400:])
    import re

    tok = re.search(r'name="dlnet-token" content="([^"]+)"', lib.http("GET", base + "/")[1]).group(
        1
    )

    def call(tool, args, timeout=300):
        st, text = lib.http(
            "POST", f"{base}/api/tool/{tool}", args, {"X-DLNet-Token": tok}, timeout
        )
        try:
            r = json.loads(text)
        except ValueError:
            return Res(False, f"HTTP {st}: {text[:300]}", None, text)
        return Res(st == 200 and r.get("ok") is True, json.dumps(r.get("result", r)), None, r)

    def command(name, values, timeout=300):
        """A CLI command through the dashboard (/api/command): a job, followed to its end, its log is the text."""
        st, text = lib.http(
            "POST",
            f"{base}/api/command",
            {"command": name, "values": values},
            {"X-DLNet-Token": tok},
            timeout,
        )
        try:
            body = json.loads(text)
        except ValueError:
            return Res(False, f"HTTP {st}: {text[:300]}", None, text)
        jid = (body.get("result") or body).get("job_id")
        if st != 200 or not jid:
            return Res(False, json.dumps(body)[:500], None, body)
        end = time.time() + timeout
        while time.time() < end:
            _, raw = lib.http(
                "GET", f"{base}/api/job/log?id={jid}", None, {"X-DLNet-Token": tok}, 30
            )
            try:
                got = json.loads(raw)
            except ValueError:
                got = {}
            job = (got.get("result") or got).get("job") or {}
            if job.get("status") in ("succeeded", "failed", "cancelled", "lost", "interrupted"):
                return Res(
                    job["status"] == "succeeded",
                    (got.get("result") or got).get("text", ""),
                    None,
                    got,
                )
            time.sleep(1)
        return Res(False, "[timeout] the job did not finish", 124)

    call.command = command
    return call


def judge_busy(ctx, r: Res):
    """A busy port is refused, and the message names who holds it (`port N is in use by <program> (pid P)`)."""
    judge_refusal(ctx, "the port is busy", r)
    if "in use by" not in r.text:
        raise Fail(f"the busy port was refused without naming the holder: {r.text[-300:]}")


def judge_refusal(ctx, what, r: Res):
    """A refused start must exit non-zero fast with a one-line message and no traceback."""
    if r.ok:
        raise Fail(f"{what}: the command succeeded but should have been refused: {r.text[-300:]}")
    check_graceful(what, r)


class Fail(Exception):
    pass


def check_graceful(what, r: Res):
    if lib.TRACE in r.text:
        raise Fail(f"{what}: a traceback reached the user:\n{r.text[-800:]}")
    if r.rc == 124 or "[timeout" in r.text:
        raise Fail(f"{what}: it hung (timeout)")
    if not r.text.strip():
        raise Fail(f"{what}: it failed silently (no message)")


def job_result(call, res: Res, timeout=300) -> Res:
    """A tool that returned a running job: poll dlnet_job until it ends."""
    try:
        body = json.loads(res.text) if res.text.lstrip().startswith("{") else {}
    except ValueError:
        body = {}
    jid = body.get("job_id")
    if (
        not jid
        or body.get("status") in ("succeeded", "done", "failed", "error", "cancelled", None)
        and body.get("status") is not None
    ):
        return Res(
            res.ok
            and body.get("ok") is not False
            and body.get("status") not in ("failed", "error", "cancelled"),
            res.text,
            None,
            res.raw,
        )
    end = time.time() + timeout
    while time.time() < end:
        r = call("dlnet_job", {"job_id": jid, "wait": 5, "log_lines": 20})
        try:
            b = json.loads(r.text)
        except ValueError:
            b = {}
        if b.get("status") in ("succeeded", "done", "failed", "error", "cancelled", "interrupted"):
            ok = b.get("status") in ("succeeded", "done") and b.get("ok") is not False
            return Res(ok, r.text, None, b)
        time.sleep(1)
    return Res(False, "[timeout] the job did not finish\n" + res.text, 124)


# ----------------------------------------------------------------------------------- operations


def run_op(ctx: Ctx, call) -> Res:
    a, d = ctx.a, ctx.data
    op = a.operation
    if op in row_extra.OPS:
        r = row_extra.run(ctx, call, cli, Res)
        more = row_extra.judge_extra(ctx, r)
        if more:
            raise Fail(more)
        return r
    tgt = d["target"]
    if a.entry == "cli":
        data = ctx.p(d["path"])
        if op in ("design", "plan"):
            out = str(ctx.ws / "runs" / "r1")
            argv = lib.design_argv(d, ctx.p(out), budget="6s")
            argv[1] = "plan" if op == "plan" and d["plugin"] != "gan" else argv[1]
            argv = [x if x != d["path"] else data for x in argv]
            return cli(ctx, argv)
        if op == "notebook":
            run, _ = ensure_run(ctx)
            return cli(ctx, [lib.DLNET, "notebook", str(run), "--data", d["path"], "--target", tgt])
        if op == "standalone":
            _, pkg = ensure_run(ctx)
            return cli(ctx, [lib.DLNET, "standalone", str(pkg)])
        if op == "paper-check":
            card = ctx.ws / "papers"
            card.mkdir(exist_ok=True)
            (card / "qa.yaml").write_text(
                CARD if ctx.a.failure != "bad-json" else "paper: [unclosed\n  - {"
            )
            return cli(ctx, [lib.DLNET, "paper", "check", ctx.p(card / "qa.yaml")])
        _, pkg = ensure_run(ctx)
        base = [lib.DLNET, "--workspace"] if False else [lib.DLNET]
        if op in ("trial", "report"):
            r = cli(ctx, [*base, "trials", "train", "--workspace", str(ctx.ws), "--package", str(pkg),
                          "--data", d["path"], *(["--target", tgt] if tgt else []), "--epochs", "2", "--json"], 600)  # fmt: skip
            if op == "trial" or not r.ok:
                return r
            body = lib.json_in(r.text) or {}
            tid = body.get("id") or (body.get("trial") or {}).get("id")
            if not tid:
                return Res(False, "no trial id in: " + r.text[-300:], r.rc)
            return cli(ctx, [*base, "trials", "report", "--workspace", str(ctx.ws), tid])
        if op == "sweep":
            space = "lr=" if a.failure == "bad-json" else "lr=0.001,0.003"
            return cli(
                ctx,
                [
                    *base,
                    "sweep",
                    "plan",
                    "--workspace",
                    str(ctx.ws),
                    "--package",
                    str(pkg),
                    "--space",
                    space,
                    "--json",
                ],
            )
        raise Skip(f"{op} has no CLI form")
    # tool entries
    data = ctx.rel_data
    if op in ("design", "plan"):
        args = {"data": data, "budget": "6s", "topk": 1, "wait": 0 if a.entry == "ui" else 240}
        if op == "design":
            args["name"] = "r1"
        if d["target"]:
            args["target"] = d["target"]
        if d["plugin"] not in ("tabular", "hsi"):
            args["plugin"] = d["plugin"]
        r = call("dlnet_design" if op == "design" else "dlnet_plan", args, 400)
        return job_result(call, r) if r.ok else r
    if op == "check-spec":
        spec = (
            {"op": "seq", "body": [{"op": "linear", "out": 8}]}
            if a.failure != "bad-json"
            else "not-a-spec"
        )
        kind, dims = ("vec", [3]) if d["plugin"] == "tabular" else ("map", [1, 8, 8])
        return call("dlnet_check_spec", {"spec": spec, "kind": kind, "dims": dims})
    if op == "paper-check":
        text = CARD if ctx.a.failure != "bad-json" else "paper: [unclosed\n  - {"
        r = call("dlnet_write_file", {"path": "papers/qa.yaml", "text": text})
        if not r.ok:
            return r
        r = call(
            "dlnet_paper",
            {"action": "check", "cards": ["papers/qa.yaml"], "wait": 0 if a.entry == "ui" else 120},
        )
        return job_result(call, r) if r.ok else r
    run, pkg = ensure_run(ctx)
    relpkg = os.path.relpath(pkg, ctx.ws)
    if op == "explain":
        return call("dlnet_explain", {"package": relpkg})
    if op == "export":
        targs = {
            "package": relpkg,
            "data": data,
            "epochs": 2,
            "wait": 0 if a.entry == "ui" else 240,
        }
        if tgt:
            targs["target"] = tgt
        tr = call("dlnet_train", targs, 400)
        tr = job_result(call, tr) if tr.ok else tr
        if not tr.ok:
            return Res(False, "could not train the package to export: " + tr.text[-300:])
        return call(
            "dlnet_export", {"package": relpkg, "data": data, "wait": 0 if a.entry == "ui" else 240}
        )
    if op in ("trial", "report"):
        args = {"package": relpkg, "data": data, "epochs": 2, "wait": 0 if a.entry == "ui" else 240}
        if tgt:
            args["target"] = tgt
        r = call("dlnet_train", args, 400)
        r = job_result(call, r) if r.ok else r
        if op == "trial" or not r.ok:
            return r
        trials = call("dlnet_trials", {"limit": 5})
        tid = json.loads(trials.text)["trials"][0]["id"]
        return call("dlnet_trial_report", {"trial": tid})
    if op == "sweep":
        space = "lr=" if a.failure == "bad-json" else "lr=0.001,0.003"
        return call("dlnet_sweep", {"action": "plan", "packages": [relpkg], "space": space})
    raise Skip(f"{op} has no MCP / UI form")


# ----------------------------------------------------------------------------------- process failures


def leftovers(ctx, wait=15):
    """Command lines of dlnet processes of this row still alive `wait` seconds after the kill."""
    end = time.time() + wait
    while True:
        left = [c for _, c in procs("dlnet") if str(ctx.ws) in c]
        if not left or time.time() > end:
            return left
        time.sleep(1)


def procs(match="dlnet"):
    """PIDs of running processes whose command line mentions `match` (this script excluded)."""
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid() and lib.in_my_container(int(pid)):
            try:
                cmd = (
                    Path(f"/proc/{pid}/cmdline")
                    .read_bytes()
                    .replace(b"\0", b" ")
                    .decode(errors="replace")
                )
            except OSError:
                continue
            if match in cmd and "row.py" not in cmd and "ulimit" not in cmd:
                out.append((int(pid), cmd))
    return out


def design_started(ctx, secs=45):
    """Wait until a design of this row is visibly running (its log or output folder exists)."""
    end = time.time() + secs
    while time.time() < end:
        if (ctx.ws / "runs").exists() and any((ctx.ws / "runs").iterdir()):
            time.sleep(2.5)
            return True
        time.sleep(0.5)
    return False


def kill_flow(ctx, sig):
    """Start the op in the background, kill it mid-run, check the workspace, run it again."""
    a = ctx.a
    if a.entry == "cli":
        if a.operation == "design":
            argv = lib.design_argv(ctx.data, str(ctx.ws / "runs" / "r1"), budget="30s")
        elif a.operation == "trial":
            _, pkg = ensure_run(ctx)
            argv = [lib.DLNET, "trials", "train", "--workspace", str(ctx.ws), "--package", str(pkg),
                    "--data", ctx.data["path"], "--epochs", "200", "--json"]  # fmt: skip
            if ctx.data["target"]:
                argv += ["--target", ctx.data["target"]]
        else:
            _, pkg = ensure_run(ctx)
            argv = [lib.DLNET, "sweep", "run", "--workspace", str(ctx.ws), "--package", str(pkg), "--data",
                    ctx.data["path"], "--space", "lr=0.001,0.003,0.01", "--epochs", "200", "--json"]  # fmt: skip
            if ctx.data["target"]:
                argv += ["--target", ctx.data["target"]]
        proc = lib.spawn(argv, env=ctx.env, cwd=ctx.cwd, log=str(ctx.base / "job.log"))
        time.sleep(8 if a.operation == "design" else 6)
        code = lib.stop(proc, sig, wait=30)
        sig_name = signal.Signals(sig).name
        print(f"killed with {sig_name}; exit code {code}")
        log = (ctx.base / "job.log").read_text(errors="replace")
        if lib.TRACE in log and sig == signal.SIGTERM:
            raise Fail(f"SIGTERM printed a traceback:\n{log[-600:]}")
        left = leftovers(ctx)
        if left:
            raise Fail(f"processes survive the kill: {left[:3]}")
    else:
        call = tool_entry(ctx)
        args = {"data": ctx.rel_data, "budget": "40s", "topk": 1, "name": "r1", "wait": 0}
        if ctx.data["target"]:
            args["target"] = ctx.data["target"]
        r = call("dlnet_design", args)
        if not r.ok:
            raise Fail(f"cannot start the job: {r.text[-300:]}")
        time.sleep(8)
        server = ctx.stdio.p if ctx.stdio else ctx.httpd
        lib.stop(server, sig, wait=30)
        print(f"server killed with {signal.Signals(sig).name}")
        ctx.stdio = ctx.httpd = None
        left = leftovers(ctx)
        if left and sig == signal.SIGKILL:
            # SIGKILL cannot be handled: an orphaned job is expected, not a finding
            print(f"orphaned after SIGKILL (expected): {len(left)} process(es)")
            for pid, cmd in procs("dlnet"):
                if str(ctx.ws) in cmd:
                    os.kill(pid, signal.SIGKILL)
        elif left:
            raise Fail(f"processes survive the kill: {left[:3]}")
    # the workspace must still be usable and the operation must work again
    for lb in ctx.ws.glob("runs/*/leaderboard.json"):
        if json.loads(lb.read_text()) is None:
            raise Fail(f"half-written {lb}")
    r = cli(ctx, [lib.DLNET, "trials", "list", "--workspace", str(ctx.ws), "--json"], 60)
    if not r.ok or lib.TRACE in r.text:
        raise Fail(f"the workspace cannot be listed after the kill: {r.text[-400:]}")
    shutil.rmtree(ctx.ws / "runs" / "r1", ignore_errors=True)
    again = (ctx.a.operation, ctx.a.entry)
    if again[0] == "design":
        r = cli(ctx, lib.design_argv(ctx.data, str(ctx.ws / "runs" / "r2"), budget="6s"))
        if not r.ok:
            raise Fail(f"the same design fails after the kill: {r.text[-400:]}")
    return "killed and recovered"


def concurrency_flow(ctx):
    """two-jobs and cancel-midrun through a server entry."""
    call = tool_entry(ctx)

    def start(name, budget):
        args = {"data": ctx.rel_data, "budget": budget, "topk": 1, "name": name, "wait": 0}
        if ctx.data["target"]:
            args["target"] = ctx.data["target"]
        return call("dlnet_design", args)

    def jid(r):
        try:
            return json.loads(r.text).get("job_id")
        except ValueError:
            return None

    if ctx.a.failure == "two-jobs":
        r1, r2 = start("j1", "10s"), start("j2", "10s")
        for r in (r1, r2):
            if lib.TRACE in r.text:
                raise Fail(f"traceback: {r.text[-400:]}")
        ids = [i for i in (jid(r1), jid(r2)) if i]
        if not jid(r1):
            raise Fail(f"the first job was not accepted: {r1.text[-300:]}")
        end = time.time() + 240
        states = {}
        while time.time() < end:
            states = {
                i: json.loads(call("dlnet_job", {"job_id": i, "log_lines": 2}).text).get("status")
                for i in ids
            }
            if all(
                s in ("succeeded", "done", "failed", "error", "cancelled") for s in states.values()
            ):
                break
            time.sleep(2)
        print(f"two jobs: second accepted={bool(jid(r2))} states={states} reply2={r2.text[:160]!r}")
        if states.get(ids[0]) not in ("succeeded", "done"):
            raise Fail(f"the first of two jobs did not succeed: {states}")
        if not jid(r2) and not r2.text.strip():
            raise Fail("the second job was refused without a message")
        return "two jobs handled"
    # cancel-midrun
    r = start("c1", "60s")
    j = jid(r)
    if not j:
        raise Fail(f"job not accepted: {r.text[-300:]}")
    time.sleep(6)
    c = call("dlnet_cancel", {"job_id": j})
    if lib.TRACE in c.text:
        raise Fail(f"traceback on cancel: {c.text[-300:]}")
    end = time.time() + 40
    status = None
    while time.time() < end:
        status = json.loads(call("dlnet_job", {"job_id": j, "log_lines": 2}).text).get("status")
        if status in ("cancelled", "failed", "error", "succeeded", "done"):
            break
        time.sleep(1)
    print(f"after cancel the job is {status}")
    if status not in ("cancelled",):
        raise Fail(f"the cancelled job ends as {status!r}, expected cancelled")
    time.sleep(2)
    workers = [c for _, c in procs("dlnet") if "design" in c and str(ctx.ws) in c]
    if workers:
        raise Fail(f"a design process is still running after cancel: {workers[:2]}")
    r = start("c2", "6s")
    if not r.ok:
        raise Fail(f"a new job after the cancel is refused: {r.text[-300:]}")
    return "cancelled cleanly"


def ctrl_c_flow(ctx):
    argv = lib.design_argv(ctx.data, str(ctx.ws / "runs" / "r1"), budget="40s")
    proc = lib.spawn(argv, env=ctx.env, cwd=ctx.cwd, log=str(ctx.base / "job.log"))
    time.sleep(8)
    code = lib.stop(proc, signal.SIGINT, wait=30)
    log = (ctx.base / "job.log").read_text(errors="replace")
    print(f"Ctrl-C: exit code {code}")
    if lib.TRACE in log:
        raise Fail(f"Ctrl-C printed a traceback:\n{log[-700:]}")
    if code == 0:
        raise Fail("Ctrl-C ended with exit code 0 as if the design had finished")
    if code not in (130, -2, 1, 2):
        raise Fail(f"unexpected exit code {code} after Ctrl-C")
    return "interrupted cleanly"


# ----------------------------------------------------------------------------------- main


def verdict(ctx, res: Res):
    must = MUST_FAIL[ctx.a.failure]
    what = f"{ctx.a.entry} {ctx.a.operation} [{ctx.a.failure}]"
    print(f"result: ok={res.ok} rc={res.rc}\n{res.text[-700:]}")
    check_graceful(what, res) if not res.ok else None
    if must is True and res.ok:
        raise Fail(f"{what}: succeeded but the product must refuse this input")
    if must is False and not res.ok:
        raise Fail(f"{what}: failed: {res.text[-500:]}")
    if res.ok and ctx.a.failure == "nan-data":
        for lb in ctx.ws.glob("runs/*/leaderboard.json"):
            if "NaN" in lb.read_text():
                raise Fail(f"NaN in {lb} after NaN input: the ranking is not trustworthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("entry", "operation", "data", "failure", "pathstyle", "env"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ctx = Ctx(a)
    try:
        if (
            a.pathstyle == "home-unset"
            and os.geteuid() != 0
            and os.environ.get("REAL_HOME")
            and os.environ.get("REAL_HOME") != os.environ.get("HOME")
        ):
            raise Skip(
                "unsetting HOME on the installed target falls back to the owner's real home (container runs cover it)"
            )
        if a.operation in (
            "explain",
            "export",
            "trial",
            "report",
            "sweep",
            "notebook",
            "standalone",
        ):
            ensure_run(ctx)  # the run they work on is made from clean data, before the failure
        if a.failure != "readonly-workspace":
            perturb(ctx)
        if a.operation in row_extra.OPS:
            row_extra.prepare(ctx)
        if a.failure in ("sigterm-resume", "sigkill-resume"):
            msg = kill_flow(
                ctx, signal.SIGTERM if a.failure == "sigterm-resume" else signal.SIGKILL
            )
        elif a.failure in ("two-jobs", "cancel-midrun"):
            msg = concurrency_flow(ctx)
        elif a.failure == "ctrl-c":
            msg = ctrl_c_flow(ctx)
        else:
            call = tool_entry(ctx) if a.entry != "cli" else None
            if a.failure == "readonly-workspace":
                perturb(ctx)
            res = run_op(ctx, call)
            verdict(ctx, res)
            msg = "ok" if res.ok else "refused gracefully"
        print(f"ROW PASS {msg}")
        return 0
    except Skip as e:
        print(f"ROW SKIP {e}")
        return 77
    except (Fail, RuntimeError, AssertionError, KeyError, ValueError) as e:
        print(f"ROW FAIL {type(e).__name__}: {e}")
        return 1
    finally:
        row_extra.cleanup(ctx) if a.operation in row_extra.OPS else None
        for proc in (ctx.httpd,):
            if proc is not None:
                lib.stop(proc)
        if ctx.stdio is not None:
            ctx.stdio.close()
        for root, dirs, files in os.walk(ctx.ws):  # undo chmod so the runner can delete the scratch
            for n in dirs + files:
                try:
                    os.chmod(os.path.join(root, n), 0o755)
                except OSError:
                    pass
        try:
            os.chmod(ctx.ws, 0o755)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
