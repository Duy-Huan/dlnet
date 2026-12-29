"""The stress rows S1..S15, run INSIDE the container on the bundled Python of the installed product:

    dlnet run-script stress_rows.py S3

The runner (qa/stress/run_stress.py) hands the parameters of thresholds.yaml in $STRESS_PARAMS (JSON)
and parses what this prints: `METRIC name=value` (compared with the `_max` / `_min` limits),
`BAD <why>` (a failed check) and a final `Sn DONE ok=N bad=M`. Standard library + numpy only.
The shared helpers (spawn, http, make_data, Report) come from qa/matrix/support/lib.py.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

if os.environ.get("SUPPORT"):
    sys.path.insert(0, os.environ["SUPPORT"])
import lib

D = lib.DLNET
ART = Path("/tmp/dlnet-stress-art")
TOKEN = "stress-token-0123456789abcdef"
CRASH_CODES = (137, 139, -9, -11)
IO_WORDS = re.compile(
    r"no space|disk|ENOSPC|read-only|permission|not writable|E-[A-Z0-9-]+", re.IGNORECASE
)


# ------------------------------------------------------------------ pure helpers (unit-tested)


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (linear interpolation, like numpy's default); 0.0 for no values."""
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return float(v[lo] + (v[hi] - v[lo]) * (k - lo))


def rss_growth_pct(samples: list[float]) -> float:
    """Growth of the resident memory: mean of the last quarter of the samples against the mean of
    the first quarter, in percent (a leak keeps climbing, a warm-up plateau does not)."""
    if not samples:
        return 0.0
    q = max(1, len(samples) // 4)
    first = sum(samples[:q]) / q
    last = sum(samples[-q:]) / q
    return 0.0 if first <= 0 else (last - first) / first * 100.0


def check_metrics_text(text: str) -> tuple[bool, str]:
    """metrics.jsonl must be whole JSON lines whose `epoch` values go up by one, never repeat."""
    prev = None
    for n, line in enumerate(text.splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            return False, f"line {n} is not JSON: {line[:60]!r}"
        if not isinstance(row, dict) or "epoch" not in row:
            continue  # the closing `final` row
        ep = row["epoch"]
        if prev is not None and ep == prev:
            return False, f"epoch {ep} repeats (line {n})"
        if prev is not None and ep != prev + 1:
            return False, f"gap between epoch {prev} and {ep} (line {n})"
        prev = ep
    return True, ""


def is_clear_failure(rc: int, out: str, codes_only: bool = True) -> bool:
    """A run is acceptable when it succeeded or failed with a message: never a traceback or a
    killed process. `codes_only` demands an `E-...` error id; otherwise an I/O wording is enough."""
    if rc == 0:
        return True
    if lib.TRACE in out or rc in CRASH_CODES or "Segmentation fault" in out or "Killed" in out:
        return False
    return bool(re.search(r"E-[A-Z0-9-]+", out) if codes_only else IO_WORDS.search(out))


def check_verdict(v: dict) -> list[str]:
    """Violations of the verdict rule (export.verdict) in a leaderboard's `verdict` block."""
    bad = []
    if v.get("beats_reference"):
        if not v["val_margin"] > v["val_noise"]:
            bad.append("beats_reference without a validation margin above the noise")
        if not v["test_margin"] > v["test_noise"]:
            bad.append("beats_reference without a test margin above the noise")
        for flag in ("single_seed", "leaky_split", "test_optimistic"):
            if v.get(flag):
                bad.append(f"beats_reference although {flag}")
    if v.get("indicative_win") and v.get("beats_reference"):
        bad.append("indicative_win and beats_reference together")
    return bad


# ------------------------------------------------------------------ plumbing


def duration_problems(obj, path: str = "", limit_s: float = 3 * 86400) -> list[str]:
    """Every number under a key that names a time span must be >= 0 and below `limit_s` (a clock
    jump must not leave a negative or absurd elapsed time in a state file)."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            span = re.search(r"(elapsed|duration|seconds|_s$|_sec)", str(k), re.IGNORECASE)
            if span and isinstance(v, (int, float)) and not isinstance(v, bool):
                if v < 0 or v > limit_s:
                    bad.append(f"{here}={v}")
            else:
                bad += duration_problems(v, here, limit_s)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:200]):
            bad += duration_problems(v, f"{path}[{i}]", limit_s)
    return bad


def cut_file(path: Path, how: str) -> int:
    """Damage a state file like a crash would: `half` keeps the first half of its bytes, `empty` none."""
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2] if how == "half" else b"")
    return len(data)


def judge_command(rc: int, out: str) -> str:
    """ "" when a command that met damaged state behaved: it either worked or refused in words,
    and neither hung nor showed a traceback."""
    if rc == 124 or "[timeout" in out:
        return "it hung"
    if lib.TRACE in out:
        return "a traceback reached the user"
    if rc != 0 and not out.strip():
        return "it failed silently"
    return ""


def params() -> dict:
    return json.loads(os.environ.get("STRESS_PARAMS", "{}"))


def metric(name: str, value) -> None:
    print(f"METRIC {name}={value}", flush=True)


def ws() -> Path:
    p = Path(os.environ["DLNET_WORKSPACE"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def count_tracebacks(*paths) -> int:
    return sum(lib.slurp(p).count(lib.TRACE) for p in paths)


def tree_rss_kb(pid: int) -> int:
    """Resident memory of a process and all its descendants, in kB (from /proc)."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        todo += kids.get(p, [])
        m = re.search(r"VmRSS:\s+(\d+)", lib.slurp(f"/proc/{p}/status"))
        total += int(m.group(1)) if m else 0
    return total


def job_obj(reply_text: str) -> dict:
    """The job dict inside an MCP tool reply (top level or under `job`)."""
    obj = lib.json_in(reply_text) or {}
    if isinstance(obj, dict) and isinstance(obj.get("job"), dict):
        return obj["job"]
    return obj if isinstance(obj, dict) else {}


def listed_job_ids(reply_text: str) -> set[str]:
    """The ids in the reply of `dlnet_jobs`: each job is named `job_id` (not `id`)."""
    jobs = (lib.json_in(reply_text) or {}).get("jobs", [])
    return {j["job_id"] for j in jobs if isinstance(j, dict) and j.get("job_id")}


def start_times(jobs_dir, ids) -> list[float]:
    """When each job started, read from the record the server writes (`jobs/<id>.json`): the reply
    of `dlnet_job` does not carry a start time. 0 for a job that has no record or never started."""
    out = []
    for i in ids:
        try:
            out.append(
                float(json.loads((Path(jobs_dir) / f"{i}.json").read_text())["started"] or 0)
            )
        except (OSError, ValueError, KeyError, TypeError):
            out.append(0.0)
    return out


def order_violations(submitted, started) -> int:
    """Pairs submitted in one order that started in the other (more than a second apart)."""
    return sum(
        1 for a in range(len(started)) for b in range(a + 1, len(started))
        if started[a] and started[b] and started[a] > started[b] + 1.0
    )  # fmt: skip


class Mcp:
    """A minimal MCP HTTP client (one session per token)."""

    def __init__(self, port: int, token: str):
        self.url = f"http://127.0.0.1:{port}/mcp"
        self.h = {"Accept": "application/json, text/event-stream"}
        if token:
            self.h["Authorization"] = f"Bearer {token}"
        self.n = 0
        self.sid = None

    def open(self) -> int:
        body = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "stress", "version": "1"}}}  # fmt: skip
        st, _, hd = lib.http_h("POST", self.url, body, self.h)
        self.sid = {k.lower(): v for k, v in hd.items()}.get("mcp-session-id")
        if self.sid:
            self.h["Mcp-Session-Id"] = self.sid
            note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            lib.http_h("POST", self.url, note, self.h)
        return st

    def call(self, method: str, prm: dict | None = None, timeout: int = 120):
        self.n += 1
        body = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": prm or {}}
        st, text, _ = lib.http_h("POST", self.url, body, self.h, timeout)
        try:
            return st, json.loads(text)
        except ValueError:
            return st, {"raw": text}

    def tool(self, name: str, args: dict | None = None, timeout: int = 120):
        st, r = self.call("tools/call", {"name": name, "arguments": args or {}}, timeout)
        text = lib.tool_text(r) if isinstance(r, dict) else ""
        return st, text


def serve(extra: list[str], port: int, log: str):
    p = lib.spawn([D, "serve", "--port", str(port), "--workspace", str(ws()), *extra], log=log)
    return p, lib.wait_http(f"http://127.0.0.1:{port}/healthz", 60)


def ui(port: int, log: str):
    p = lib.spawn([D, "ui", "--no-browser", "--port", str(port), "--workspace", str(ws())], log=log)
    up = lib.wait_http(f"http://127.0.0.1:{port}/", 60)
    tok = ""
    if up:
        m = re.search(
            r'name="dlnet-token" content="([^"]+)"', lib.http("GET", f"http://127.0.0.1:{port}/")[1]
        )
        tok = m.group(1) if m else ""
    return p, up, tok


def base_design(rep, name="base", budget="10s") -> tuple[dict, Path | None]:
    """A small tabular design run: the data and its first package (needed to train a trial)."""
    data = lib.make_data("tab-binary", str(ws() / "data"))
    out = ws() / "runs" / name
    rc, o = lib.sh(lib.design_argv(data, str(out), budget=budget), timeout=600)
    rep.check(f"base design {name}", rc == 0, o[-300:])
    pk = sorted(out.glob("top*"))
    return data, (pk[0] if pk else None)


def finish(tag: str, rep) -> int:
    """Print the closing marker the runner waits for; copy logs as artifacts."""
    ART.mkdir(parents=True, exist_ok=True)
    for f in ws().glob("*.log"):
        shutil.copy2(f, ART / f.name)
    print(f"{tag} DONE ok={rep.ok} bad={rep.bad}", flush=True)
    return 1 if rep.bad else 0


# ------------------------------------------------------------------ S1


def s1() -> int:
    P, rep = params(), lib.Report("S1")
    data, pk = base_design(rep)
    if pk is None:
        return finish("S1", rep)
    mcp_port, ui_port = P["mcp_port"], P["dashboard_port"]
    sp, up = serve(
        ["--token", TOKEN, "--max-jobs", str(P["max_jobs"])], mcp_port, str(ws() / "serve.log")
    )
    up_ui = ui_port and ui(ui_port, str(ws() / "ui.log"))
    dash_errors, stop = [0], threading.Event()
    try:
        rep.check("the MCP server starts", up, lib.slurp(ws() / "serve.log")[-300:])
        rep.check("the dashboard starts", up_ui and up_ui[1], lib.slurp(ws() / "ui.log")[-300:])
        if not (up and up_ui and up_ui[1]):
            return finish("S1", rep)
        c = Mcp(mcp_port, TOKEN)
        c.open()

        def poll():  # the dashboard is read while the queue is busy
            hdr = {"X-DLNet-Token": up_ui[2]}
            while not stop.is_set():
                for path in ("/api/jobs", "/api/runs", "/api/overview"):
                    st, _ = lib.http(
                        "GET", f"http://127.0.0.1:{ui_port}{path}", headers=hdr, timeout=30
                    )
                    dash_errors[0] += st != 200
                stop.wait(0.5)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        submitted: list[str] = []
        for i in range(max(P["designs"], P["trials"])):
            if i < P["designs"]:
                _, t = c.tool("dlnet_design", {"data": data["path"], "target": "y", "budget": P["design_budget"],
                                               "topk": 1, "name": f"s1-d{i}", "wait": 0})  # fmt: skip
                submitted.append(job_obj(t).get("id") or job_obj(t).get("job_id") or "")
            if i < P["trials"]:
                _, t = c.tool("dlnet_train", {"package": str(pk), "data": data["path"], "target": "y",
                                              "epochs": P["trial_epochs"], "seed": i, "wait": 0})  # fmt: skip
                submitted.append(job_obj(t).get("id") or job_obj(t).get("job_id") or "")
        rep.check("every submit returned a job id", all(submitted), submitted)
        end, states = time.time() + P["timeout_s"], {}
        while time.time() < end:
            for jid in [
                j
                for j in submitted
                if j
                and states.get(j, {}).get("status")
                not in ("succeeded", "failed", "cancelled", "lost")
            ]:
                _, t = c.tool("dlnet_job", {"job_id": jid, "wait": 5})
                states[jid] = job_obj(t)
            if all(
                states.get(j, {}).get("status") in ("succeeded", "failed", "cancelled", "lost")
                for j in submitted
                if j
            ):
                break
        stop.set()
        th.join(10)
        _, t = c.tool("dlnet_jobs", {"limit": 500})
        listed = listed_job_ids(t)
        lost = sum(
            1
            for j in submitted
            if j not in listed
            or states.get(j, {}).get("status") in (None, "lost", "queued", "running")
        )
        failed = sum(
            1 for j in submitted if states.get(j, {}).get("status") in ("failed", "cancelled")
        )
        order = order_violations(submitted, start_times(ws() / "jobs", submitted))
        corrupt = 0
        for f in ws().rglob("metrics.jsonl"):
            ok, why = check_metrics_text(lib.slurp(f))
            if not ok:
                corrupt += 1
                lib.say(f"BAD {f}: {why}")
        metric("lost_jobs", lost)
        metric("failed_jobs", failed)
        metric("order_violations", order)
        metric("corrupt_metrics", corrupt)
        metric("dashboard_errors", dash_errors[0])
        metric("tracebacks", count_tracebacks(ws() / "serve.log", ws() / "ui.log"))
    finally:
        stop.set()
        lib.stop(sp)
        if up_ui:
            lib.stop(up_ui[0])
    return finish("S1", rep)


# ------------------------------------------------------------------ S2


def s2() -> int:
    P, rep = params(), lib.Report("S2")
    data = lib.make_data("tab-binary", str(ws() / "data"))
    lib.sh(lib.design_argv(data, str(ws() / "runs" / "seed"), budget="8s"), timeout=300)
    port = P["dashboard_port"]
    p, up, tok = ui(port, str(ws() / "ui.log"))
    try:
        if not rep.check("the dashboard starts", up and tok, lib.slurp(ws() / "ui.log")[-300:]):
            return finish("S2", rep)
        lat: list[float] = []
        errs, stop = [0], threading.Event()
        lk = threading.Lock()
        hdr = {"X-DLNet-Token": tok}

        def tab(n: int):
            paths = ["/api/state", "/api/jobs", "/api/runs", "/api/overview"]
            i = n
            while not stop.is_set():
                t0 = time.time()
                st, _ = lib.http(
                    "GET",
                    f"http://127.0.0.1:{port}{paths[i % len(paths)]}",
                    headers=hdr,
                    timeout=30,
                )
                with lk:
                    lat.append((time.time() - t0) * 1000)
                    errs[0] += st != 200
                i += 1
                stop.wait(P["poll_interval_s"])

        tabs = [threading.Thread(target=tab, args=(n,), daemon=True) for n in range(P["tabs"])]
        for t in tabs:
            t.start()
        rss, end = [], time.time() + P["duration_s"]
        warm = time.time() + min(60, P["duration_s"] * 0.1)
        while time.time() < end:
            time.sleep(min(10, max(1.0, P["duration_s"] / 60)))
            if time.time() > warm:
                rss.append(tree_rss_kb(p.pid))
        stop.set()
        for t in tabs:
            t.join(15)
        metric("rss_growth_pct", round(rss_growth_pct(rss), 2))
        metric("api_p95_ms", round(percentile(lat, 95), 1))
        metric("errors", errs[0])
        metric("requests", len(lat))
    finally:
        lib.stop(p)
    return finish("S2", rep)


# ------------------------------------------------------------------ S3


def s3() -> int:
    P, rep = params(), lib.Report("S3")
    ws()
    lib.make_data("tab-binary", str(ws() / "data"))
    port = P["mcp_port"]
    p, up = serve(["--token", TOKEN], port, str(ws() / "serve.log"))
    try:
        if not rep.check("the MCP server starts", up, lib.slurp(ws() / "serve.log")[-300:]):
            return finish("S3", rep)
        good = Mcp(port, TOKEN)
        rep.check("a session opens with the right token", good.open() == 200, "initialize")
        tools = [("dlnet_info", {}), ("dlnet_jobs", {"limit": 5}), ("dlnet_trials", {}),
                 ("dlnet_files", {}), ("dlnet_zoo", {}), ("dlnet_profile", {"data": "data/data.csv", "target": "y"})]  # fmt: skip
        res = {"five_xx": 0, "wrong_accepted": 0, "right_rejected": 0, "transport_errors": 0}
        lk = threading.Lock()
        errors: list[str] = []

        def one(i: int):
            wrong = i % int(P["wrong_token_every"]) == 0
            name, args = tools[i % len(tools)]
            c = good if not wrong else Mcp(port, f"wrong-{i}")
            if wrong:
                c.sid = None
            body = {
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }
            st, text, _ = lib.http_h("POST", c.url, body, dict(c.h), 120)
            with lk:
                if st == 0:
                    res["transport_errors"] += 1
                    errors.append(text[:200])
                elif st >= 500:
                    res["five_xx"] += 1
                elif wrong and st < 300:
                    res["wrong_accepted"] += 1
                elif not wrong and st in (401, 403):
                    res["right_rejected"] += 1

        with cf.ThreadPoolExecutor(max_workers=int(P["workers"])) as pool:
            list(pool.map(one, range(int(P["calls"]))))
        for k, v in res.items():
            metric(k, v)
        for e in sorted(set(errors)):
            lib.say(f"transport error: {e}")  # not a BAD line: the limit above judges it
        metric("tracebacks", count_tracebacks(ws() / "serve.log"))
    finally:
        lib.stop(p)
    return finish("S3", rep)


# ------------------------------------------------------------------ S4


def write_big_csv(path: Path, rows: int) -> None:
    rng = lib.np.random.default_rng(3)
    with open(path, "w", encoding="utf-8") as f:
        f.write("a,b,c,y\n")
        for start in range(0, rows, 100_000):
            n = min(100_000, rows - start)
            x = rng.random((n, 3))
            y = (x[:, 0] + x[:, 1] > 1).astype(int)
            f.writelines(
                f"{a:.5f},{b:.5f},{c:.5f},{t}\n" for (a, b, c), t in zip(x.tolist(), y.tolist())
            )


def write_big_hsi(path: Path, shape: str) -> None:
    h, w, bands = (int(x) for x in shape.split("x"))
    rng = lib.np.random.default_rng(4)
    rr, cc = lib.np.mgrid[0:h, 0:w]
    gt = ((rr // 2 + cc // 2) % 4 + 1).astype(lib.np.int64)
    base = lib.np.cumsum(rng.normal(size=(4, bands)), axis=1).astype(lib.np.float32)
    cube = base[gt - 1] + rng.normal(scale=0.8, size=(h, w, bands)).astype(lib.np.float32)
    lib.np.savez(path, cube=cube, gt=gt)


def s4() -> int:
    P, rep = params(), lib.Report("S4")
    d = ws() / "data"
    d.mkdir(parents=True, exist_ok=True)
    unclear, tr = 0, 0
    jobs = [("tabular", lambda: write_big_csv(d / "big.csv", int(P["tabular_rows"])),
             [D, "design", "-d", str(d / "big.csv"), "-t", "y", "-b", P["budget"], "-k", "1", "-o", str(ws() / "runs" / "big")]),
            ("hsi", lambda: write_big_hsi(d / "big.npz", P["hsi_shape"]),
             [D, "design", "-d", str(d / "big.npz"), "-b", P["budget"], "-k", "1", "-o", str(ws() / "runs" / "hsi")])]  # fmt: skip
    for name, make, argv in jobs:
        try:
            make()
        except MemoryError:
            rep.check(
                f"{name}: the data can be written", False, "MemoryError while making the data"
            )
            continue
        rc, out = lib.sh(argv, timeout=int(P["timeout_s"]))
        ART.mkdir(parents=True, exist_ok=True)
        (ART / f"{name}.log").write_text(out, encoding="utf-8")
        clear = is_clear_failure(rc, out)
        tr += lib.TRACE in out
        unclear += not clear
        metric(f"{name}_rc", rc)
        rep.check(f"{name}: finished or a clear E-... error (exit {rc})", clear, out[-400:])
        for f in d.glob("big.*"):
            f.unlink()  # free the disk for the next dataset
    metric("tracebacks", tr)
    metric("unclear_failures", unclear)
    return finish("S4", rep)


# ------------------------------------------------------------------ S5


def trial_dirs() -> list[Path]:
    return sorted(p.parent for p in ws().rglob("trial.json"))


def trial_status(d: Path) -> str:
    return (lib.read_json(d / "trial.json") or {}).get("status", "?")


def list_trials() -> list[dict]:
    _, out = lib.sh([D, "trials", "list", "--workspace", str(ws()), "--json"], timeout=120)
    obj = lib.json_in(out)
    if isinstance(obj, dict):
        obj = obj.get("trials", [])
    return [t for t in (obj or []) if isinstance(t, dict)]


def s5() -> int:
    P, rep = params(), lib.Report("S5")
    rng = random.Random(P["seed"])
    data, pk = base_design(rep)
    if pk is None:
        return finish("S5", rep)
    trained = [D, "trials", "train", "--workspace", str(ws()), "--package", str(pk), "--data", data["path"],
               "--target", "y", "--epochs", str(P["epochs"]), "--json"]  # fmt: skip
    logf = ws() / "s5.log"
    kills, restarts, tb = 0, 0, 0
    current = None  # the trial id being resumed
    deadline = time.time() + P["timeout_s"]

    def start(argv):
        nonlocal tb
        tb += count_tracebacks(logf)  # of the process before: the next one writes the file anew
        return lib.spawn(argv, log=str(logf))

    proc = start(trained)
    while kills < P["kills"] and time.time() < deadline:
        try:
            proc.wait(timeout=rng.uniform(0.3, P["max_kill_delay_s"]))
            finished = True  # it ended on its own before the kill
        except subprocess.TimeoutExpired:
            finished = False
        if finished:
            ts = list_trials()
            cur = next((t for t in ts if t["id"] == current), None) if current else None
            if (
                cur and cur.get("status") != "succeeded"
            ):  # a resume that ended early: a real failure
                rep.check(
                    f"resume of {current} ended in {cur.get('status')}",
                    False,
                    lib.slurp(logf)[-300:],
                )
                break
            restarts += 1  # it finished: train a longer one so there is something left to kill
            P["epochs"] = int(P["epochs"]) * 2
            trained[trained.index("--epochs") + 1] = str(P["epochs"])
            proc, current = start(trained), None
            time.sleep(0.5)
            continue
        lib.stop(proc, signal.SIGKILL, wait=15)
        kills += 1
        ts = list_trials()
        ids = [t["id"] for t in ts if t.get("status") != "succeeded"]
        current = (ids or [t["id"] for t in ts] or [None])[0]
        d = next((x for x in trial_dirs() if x.name == current), None)
        if current is None or d is None or not (d / "last.pt").exists():
            restarts += 1  # killed before its first checkpoint: nothing to resume, start again
            proc = start(trained)
            continue
        proc = start([D, "trials", "resume", current, "--workspace", str(ws()), "--json"])
    try:
        proc.wait(timeout=max(60, deadline - time.time()))
    except subprocess.TimeoutExpired:
        lib.stop(proc, signal.SIGKILL, wait=15)
    # a last resume for a trial that was killed and never finished
    for t in list_trials():
        if t.get("status") != "succeeded":
            _, o = lib.sh(
                [D, "trials", "resume", t["id"], "--workspace", str(ws()), "--json"],
                timeout=max(60, int(deadline - time.time())),
            )
            tb += lib.TRACE in o
    lost, not_restarted, inconsistent = 0, 0, 0
    for d in trial_dirs():
        st, text = trial_status(d), lib.slurp(d / "metrics.jsonl")
        ok, why = check_metrics_text(text)
        inconsistent += not ok
        if not ok:
            lib.say(f"BAD {d.name}: {why}")
        if st != "succeeded":
            # killed before the first epoch ended: no training is lost, but `resume` must start it
            # again (BUG-051; up to 2.12.0 it refused)
            trained_some = '"epoch"' in text
            lost += trained_some
            not_restarted += not trained_some
            err = (lib.read_json(d / "trial.json") or {}).get("error")
            lib.say(f"BAD {d.name}: {st} after {text.count(chr(10))} epochs; {err}")
    metric("kills_done", kills)
    metric("restarts", restarts)
    metric("lost_for_good", lost)
    metric("not_restarted", not_restarted)
    metric("inconsistent", inconsistent)
    metric("tracebacks", tb + count_tracebacks(logf))
    return finish("S5", rep)


# ------------------------------------------------------------------ S6


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def damaged(before: dict[str, str], root: Path) -> int:
    after = tree_hashes(root)
    return sum(1 for k, v in before.items() if after.get(k) != v)


def fill_disk(path: Path) -> None:
    """Write until nothing fits. Unbuffered: a file object keeps the block that did not fit and
    writes it again when it is closed, which raises a second time."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        with contextlib.suppress(OSError):
            while True:
                os.write(fd, b"\0" * 65536)
    finally:
        os.close(fd)


def as_user(name: str):
    import pwd

    pw = pwd.getpwnam(name)
    return pw


def s6() -> int:
    P, rep = params(), lib.Report("S6")
    small = Path("/stress-small")
    if not rep.check(
        "the small tmpfs is mounted",
        small.is_dir() and os.access(small, os.W_OK),
        "no /stress-small",
    ):
        return finish("S6", rep)
    os.environ["DLNET_WORKSPACE"] = str(small / "ws")
    data = lib.make_data("tab-binary", str(ws() / "data"))
    old = ws() / "runs" / "old"
    rc, o = lib.sh(lib.design_argv(data, str(old), budget=P["budget"]), timeout=600)
    rep.check("the first design fits and finishes", rc == 0, o[-300:])
    before = tree_hashes(old)
    unclear = tb = dmg = 0

    def verdict(label: str, rc2: int, out: str):
        nonlocal unclear, tb
        clear = is_clear_failure(rc2, out, codes_only=False)
        tb += lib.TRACE in out
        unclear += not clear
        rep.check(
            f"{label}: finished or failed with a clear message (exit {rc2})", clear, out[-400:]
        )

    # 1. the disk fills while a design runs
    argv = lib.design_argv(data, str(ws() / "runs" / "mid"), budget=P["budget"])
    log = ws().parent / "mid.log"
    proc = lib.spawn(argv, log=str(log))
    time.sleep(3)
    filler = small / "filler.bin"
    fill_disk(filler)
    try:
        rc2 = proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        lib.stop(proc, signal.SIGKILL)
        rc2 = 124
    verdict("disk full mid-run", rc2, lib.slurp(log))
    # 2. a design that starts on a full disk
    rc3, o3 = lib.sh(
        lib.design_argv(data, str(ws() / "runs" / "full"), budget=P["budget"]), timeout=600
    )
    verdict("disk already full", rc3, o3)
    dmg += damaged(before, old)
    filler.unlink(missing_ok=True)
    rc4, o4 = lib.sh([D, "trials", "list", "--workspace", str(ws()), "--json"])
    rep.check(
        "the workspace is usable once space is free", rc4 == 0 and lib.TRACE not in o4, o4[-300:]
    )
    # 3. a read-only workspace (an unprivileged user cannot write into it)
    lib.sh(["useradd", "-m", "stress"])
    pw = as_user("stress")
    ro = Path("/tmp/stress-ro")
    shutil.copytree(small / "ws" / "runs" / "old", ro / "runs" / "old")
    shutil.copytree(small / "ws" / "data", ro / "data")
    keep = tree_hashes(ro / "runs" / "old")
    for root, dirs, _ in os.walk(ro):
        for x in [root, *[os.path.join(root, d) for d in dirs]]:
            os.chown(x, pw.pw_uid, pw.pw_gid)
    for root, dirs, files in os.walk(ro):
        for x in [root, *[os.path.join(root, d) for d in dirs]]:
            os.chmod(x, 0o555)
    ro_data = {**data, "path": str(ro / "data" / "data.csv")}
    r = subprocess.run(
        lib.design_argv(ro_data, str(ro / "runs" / "new"), budget=P["budget"]),
        capture_output=True, text=True, check=False, timeout=600, user=pw.pw_uid, group=pw.pw_gid,
        env={**os.environ, "HOME": pw.pw_dir, "DLNET_WORKSPACE": str(ro)},
    )  # fmt: skip
    verdict("read-only workspace", r.returncode, (r.stdout or "") + (r.stderr or ""))
    dmg += sum(1 for k, v in keep.items() if tree_hashes(ro / "runs" / "old").get(k) != v)
    metric("old_data_damaged", dmg)
    metric("tracebacks", tb)
    metric("unclear_failures", unclear)
    return finish("S6", rep)


# S7 (the update chain) is driven by the runner from outside the container: an rpm upgrade replaces
# the Python this script runs on, so no row can survive its own update. See run_update_chain().


# ------------------------------------------------------------------ S8


def s8() -> int:
    P, rep = params(), lib.Report("S8")
    d = ws() / "data"
    d.mkdir(parents=True, exist_ok=True)
    write_big_hsi(d / "scene.npz", P["hsi_shape"])
    out = ws() / "runs" / "long"
    log = ws() / "design.log"
    t0 = time.time()
    proc = lib.spawn(
        [
            D,
            "design",
            "-d",
            str(d / "scene.npz"),
            "-b",
            f"{int(P['budget_s'])}s",
            "-k",
            "1",
            "-o",
            str(out),
        ],
        log=str(log),
    )
    rss, size, last_change, gap = [], -1, time.time(), 0.0
    while proc.poll() is None:
        time.sleep(P["sample_interval_s"])
        rss.append(tree_rss_kb(proc.pid))
        now, cur = time.time(), len(lib.slurp(log))
        if cur != size:
            size, last_change = cur, now
        gap = max(gap, now - last_change)
    elapsed = time.time() - t0
    rep.check(
        f"the design ends with exit 0 after {elapsed:.0f}s",
        proc.returncode == 0,
        lib.slurp(log)[-300:],
    )
    v = (lib.read_json(out / "leaderboard.json") or {}).get("verdict")
    rep.check("a leaderboard with a verdict was written", isinstance(v, dict), "leaderboard.json")
    viol = check_verdict(v) if isinstance(v, dict) else ["no verdict"]
    for x in viol:
        lib.say(f"BAD verdict: {x}")
    skip = len(rss) // 10  # the warm-up
    metric("rss_growth_pct", round(rss_growth_pct(rss[skip:]), 2))
    metric("checkpoint_gap_s", round(gap, 1))
    metric("verdict_violations", len(viol))
    metric("tracebacks", count_tracebacks(log))
    metric("samples", len(rss))
    return finish("S8", rep)


# ------------------------------------------------------------------ S9: a workspace with 1000 trials and 200 runs


def train_one(rep, pk: Path, data: dict, epochs: int = 1) -> str | None:
    rc, o = lib.sh([D, "trials", "train", "--workspace", str(ws()), "--package", str(pk), "--data", data["path"],
                    "--target", "y", "--epochs", str(epochs), "--json"], timeout=600)  # fmt: skip
    body = lib.json_in(o) or {}
    tid = body.get("id") or (body.get("trial") or {}).get("id")
    rep.check("one real trial to copy", rc == 0 and tid, o[-300:])
    return tid


def timed(fn):
    t0 = time.time()
    out = fn()
    return round(time.time() - t0, 2), out


def s9() -> int:
    P, rep = params(), lib.Report("S9")
    data, pk = base_design(rep)
    if pk is None:
        return finish("S9", rep)
    tid = train_one(rep, pk, data)
    src = next((d for d in trial_dirs() if d.name == tid), None)
    if not src:
        return finish("S9", rep)
    for n in range(int(P["trials"]) - 1):  # copies of a real trial, each under its own id
        new = f"{tid}-x{n:04d}"
        dst = src.parent / new
        shutil.copytree(src, dst)
        for f in dst.rglob("*"):
            if f.is_file() and f.suffix in (".json", ".jsonl", ".yaml", ".txt", ".log"):
                f.write_text(f.read_text(errors="replace").replace(tid, new))
    for n in range(int(P["runs"]) - 1):
        shutil.copytree(ws() / "runs" / "base", ws() / "runs" / f"base-x{n:03d}")
    listed_s, (_rc, out) = timed(lambda: lib.sh([D, "trials", "list", "--workspace", str(ws()), "--json", "--limit", "5000"], timeout=300))  # fmt: skip
    obj = lib.json_in(out)
    obj = obj.get("trials", []) if isinstance(obj, dict) else (obj or [])
    metric("trials_listed", len(obj))
    metric("trials_list_s", listed_s)
    port = P["dashboard_port"]
    p, up, tok = ui(port, str(ws() / "ui.log"))
    mcp_p, mcp_up = serve(["--token", TOKEN], P["mcp_port"], str(ws() / "serve.log"))
    errors = 0
    try:
        rep.check(
            "the dashboard starts on the big workspace",
            up and tok,
            lib.slurp(ws() / "ui.log")[-300:],
        )
        hdr = {"X-DLNet-Token": tok}
        for name, path in (
            ("api_runs_s", "/api/runs"),
            ("api_state_s", "/api/state"),
            ("api_overview_s", "/api/overview"),
        ):
            secs, (st, _body) = timed(lambda path=path: lib.http("GET", f"http://127.0.0.1:{port}{path}", headers=hdr, timeout=120))  # fmt: skip
            errors += st != 200
            metric(name, secs)
        if mcp_up:
            m = Mcp(P["mcp_port"], TOKEN)
            m.open()
            for name, tool, args in (
                ("mcp_trials_s", "dlnet_trials", {"limit": 50}),
                ("mcp_jobs_s", "dlnet_jobs", {}),
            ):
                secs, (st, text) = timed(lambda tool=tool, args=args: m.tool(tool, args, 120))
                errors += st != 200 or not text
                metric(name, secs)
        else:
            errors += 1
        metric("ui_rss_mb", round(tree_rss_kb(p.pid) / 1024, 1))
    finally:
        lib.stop(p)
        lib.stop(mcp_p)
    metric("errors", errors)
    metric("tracebacks", count_tracebacks(ws() / "ui.log", ws() / "serve.log"))
    return finish("S9", rep)


# ------------------------------------------------------------------ S10: the GPU memory is taken by another process


HOLDER = (
    "import sys, time, torch\n"
    "free, total = torch.cuda.mem_get_info()\n"
    "keep = int(float(sys.argv[1]) * 2**20)\n"
    "x = torch.empty(max(free - keep, 0), dtype=torch.uint8, device='cuda')\n"
    "print('HOLDING', free // 2**20, 'MiB free before', flush=True)\n"
    "time.sleep(10**6)\n"
)


def s10() -> int:
    P, rep = params(), lib.Report("S10")
    probe = lib.sh([lib.system_python() or sys.executable, "-c",
                    "import torch;print(torch.cuda.is_available())"], timeout=120)  # fmt: skip
    if "True" not in probe[1]:
        print(
            "SKIP no CUDA device is visible in the container (run with --gpu on a machine with a GPU environment)"
        )
        return finish("S10", rep)
    py = lib.system_python() or sys.executable
    holder = lib.spawn([py, "-c", HOLDER, str(P["leave_mb"])], log=str(ws() / "holder.log"))
    time.sleep(20)
    hang, unclear, tb = 0, 0, 0
    try:
        data = lib.make_data("tab-binary", str(ws() / "data"))
        rc, o = lib.sh([*lib.design_argv(data, str(ws() / "runs" / "full"), budget="20s"), "--device", "cuda"], timeout=int(P["timeout_s"]))  # fmt: skip
        hang += rc == 124
        tb += lib.TRACE in o
        unclear += rc != 0 and not re.search(r"memory|CUDA|GPU|device", o, re.IGNORECASE)
        rep.check(
            "design on a full GPU ends in words or in a leaderboard",
            rc == 124 or judge_command(rc, o) == "",
            o[-300:],
        )
        for pk in sorted((ws() / "runs" / "full").glob("top*"))[:1]:
            rc, o = lib.sh([D, "trials", "train", "--workspace", str(ws()), "--package", str(pk), "--data", data["path"],
                            "--target", "y", "--epochs", "2", "--device", "cuda", "--json"], timeout=int(P["timeout_s"]))  # fmt: skip
            hang += rc == 124
            tb += lib.TRACE in o
            unclear += rc != 0 and not re.search(r"memory|CUDA|GPU|device", o, re.IGNORECASE)
    finally:
        lib.stop(holder, signal.SIGKILL, wait=15)
    time.sleep(5)
    rc, o = lib.sh(lib.design_argv(data, str(ws() / "runs" / "after"), budget="15s"), timeout=600)
    rep.check("after the other process left, a design works again", rc == 0, o[-300:])
    metric("hangs", hang)
    metric("tracebacks", tb)
    metric("unclear_failures", unclear)
    metric("recovered", int(rc == 0))
    return finish("S10", rep)


# ------------------------------------------------------------------ S11: concurrent merges in one project


def s11() -> int:
    P, rep = params(), lib.Report("S11")
    env = {**os.environ, "HOME": str(ws() / "home")}
    (ws() / "home").mkdir(exist_ok=True)
    for k, v in (("user.email", "qa@example.invalid"), ("user.name", "QA")):
        lib.sh(["git", "config", "--global", k, v], env=env)
    proj = ws() / "project"
    rc, o = lib.sh([D, "project", "new", str(proj), "--git"], env=env, timeout=300)
    rep.check("project new --git", rc == 0, o[-300:])
    ids = []
    for n in range(int(P["experiments"])):
        rc, o = lib.sh([D, "exp", "start", f"idea {n}", "--repo", str(proj)], env=env, timeout=300)
        m = re.search(r"^(E\d+):", o, re.MULTILINE)
        rep.check(f"exp start {n}", rc == 0 and m, o[-200:])
        if m:
            ids.append(m.group(1))
    head = lib.sh(["git", "-C", str(proj), "rev-parse", "HEAD"], env=env)[1].strip()
    t0, procs = time.time(), []
    for rnd in range(int(P["rounds"])):  # every experiment is merged by several processes at once
        for i in ids:
            procs.append((i, lib.spawn([D, "exp", "merge", i, "--repo", str(proj), "--lock-timeout", "60"], env=env,
                                       log=str(ws() / f"merge-{i}-{rnd}.log"))))  # fmt: skip
    hung = silent = tb = 0
    for i, pr in procs:
        try:
            pr.wait(timeout=P["timeout_s"])
        except subprocess.TimeoutExpired:
            hung += 1
            lib.stop(pr, signal.SIGKILL, wait=15)
    for f in ws().glob("merge-*.log"):
        text = lib.slurp(f)
        tb += lib.TRACE in text
        silent += not text.strip()
    fsck = lib.sh(["git", "-C", str(proj), "fsck", "--no-dangling"], env=env, timeout=300)
    after = lib.sh(["git", "-C", str(proj), "rev-parse", "HEAD"], env=env)[1].strip()
    locks = list(
        proj.glob(".git/**/*.lock")
    )  # git's own (index.lock): a crash leaves one; DLNet's flock files stay by design
    rc, o = lib.sh([D, "exp", "list", "--repo", str(proj), "--json"], env=env, timeout=120)
    metric("merges_started", len(procs))
    metric("seconds", round(time.time() - t0, 1))
    metric("hung", hung)
    metric("silent", silent)
    metric("tracebacks", tb)
    metric("repo_corrupt", int(fsck[0] != 0))
    metric(
        "main_moved", int(after != head)
    )  # every merge here is refused by the gates: main must not move
    metric("git_locks_left", len(locks))
    metric("exp_list_broken", int(rc != 0 or lib.TRACE in o))
    return finish("S11", rep)


# ------------------------------------------------------------------ S12: truncated state files


def state_files() -> list[Path]:
    home = Path(os.environ.get("HOME", "/root"))
    cands = [home / ".dlnet" / "projects.json", home / ".dlnet" / "ui.json"]
    for pat in (
        "runs/*/leaderboard.json",
        "runs/*/profile.json",
        "trials/**/trial.json",
        "trials/**/metrics.jsonl",
        "jobs/*.json",
        "*.json",
    ):
        cands += sorted(ws().glob(pat))[:2]
    seen, out = set(), []
    for c in cands:
        if c.is_file() and c.stat().st_size > 8 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def s12() -> int:
    P, rep = params(), lib.Report("S12")
    data, pk = base_design(rep)
    if pk is None:
        return finish("S12", rep)
    train_one(rep, pk, data)
    port = P["dashboard_port"]
    p, _up, _tok = ui(port, str(ws() / "ui.log"))  # writes ~/.dlnet/ui.json and the job registry
    lib.stop(p)
    cmds = [[D, "info", "--json"], [D, "trials", "list", "--workspace", str(ws()), "--json"],
            [D, "doctor", "--json", "--offline", "--no-smoke"], [D, "zoo", "--json"],
            [D, "plot", "list", "--workspace", str(ws())]]  # fmt: skip
    damaged = hung = silent = tb = not_recovered = 0
    for f in state_files():
        for how in ("half", "empty"):
            original = f.read_bytes()
            cut_file(f, how)
            damaged += 1
            for argv in cmds:
                rc, o = lib.sh(argv, timeout=P["command_timeout_s"])
                why = judge_command(rc, o)
                if why:
                    lib.say(f"BAD {argv[1]} with {f.name} {how}: {why}: {o.strip()[-200:]}")
                    hung += why == "it hung"
                    silent += why == "it failed silently"
                    tb += why.startswith("a traceback")
            q, up2, tok2 = ui(
                port, str(ws() / "ui-damaged.log")
            )  # the dashboard starts on damaged state
            if up2:
                st, _ = lib.http(
                    "GET",
                    f"http://127.0.0.1:{port}/api/state",
                    headers={"X-DLNet-Token": tok2},
                    timeout=60,
                )
                if st >= 500:
                    lib.say(f"BAD dashboard answered {st} with {f.name} {how}")
                    silent += 1
            else:
                lib.say(
                    f"BAD the dashboard did not start with {f.name} {how}: {lib.slurp(ws() / 'ui-damaged.log')[-200:]}"
                )
                silent += 1
            lib.stop(q)
            tb += count_tracebacks(ws() / "ui-damaged.log")
            f.write_bytes(original)
            rc, o = lib.sh([D, "trials", "list", "--workspace", str(ws()), "--json"], timeout=120)
            not_recovered += rc != 0 or lib.TRACE in o
    metric("files_damaged", damaged)
    metric("hung", hung)
    metric("silent", silent)
    metric("tracebacks", tb)
    metric("not_recovered", not_recovered)
    return finish("S12", rep)


# ------------------------------------------------------------------ S13: the network goes away


class FlakyServer(threading.Thread):
    """A TCP server on 127.0.0.1 that misbehaves like a network that is lost: `refuse` closes at once,
    `stall` accepts and never answers, `cut` sends the start of an answer and closes."""

    def __init__(self, mode: str):
        super().__init__(daemon=True)
        import socket

        self.mode = mode
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(32)
        self.port = self.sock.getsockname()[1]
        self.held: list = []
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            if self.mode == "stall":
                self.held.append(c)
            elif self.mode == "cut":
                with contextlib.suppress(OSError):
                    c.sendall(
                        b'HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nContent-Type: application/json\r\n\r\n{"data": ['
                    )
                    time.sleep(0.2)
                c.close()
            else:
                c.close()

    def close(self):
        self.stop_flag = True
        self.sock.close()
        for c in self.held:
            with contextlib.suppress(OSError):
                c.close()


def s13() -> int:
    P, rep = params(), lib.Report("S13")
    hang = silent = tb = changed = half_env = blocked = 0
    version = lib.sh([D, "--version"])[1].strip()
    base_env = {
        **os.environ,
        "DLNET_ENV_DIR": str(ws() / "env"),
        "PIP_RETRIES": "0",
        "PIP_DEFAULT_TIMEOUT": "5",
    }
    for mode in ("refuse", "stall", "cut"):
        srv = FlakyServer(mode)
        srv.start()
        proxy = f"http://127.0.0.1:{srv.port}"
        env = {
            **base_env,
            "HTTPS_PROXY": proxy,
            "HTTP_PROXY": proxy,
            "https_proxy": proxy,
            "http_proxy": proxy,
        }
        try:
            for name, argv, limit in (
                ("update --check", [D, "update", "--check"], P["update_timeout_s"]),
                ("update --yes", [D, "update", "--yes"], P["update_timeout_s"]),
                (
                    "env setup",
                    [
                        D,
                        "env",
                        "setup",
                        "--wheel",
                        "cpu",
                        "--index-url",
                        f"http://127.0.0.1:{srv.port}/simple",
                    ],
                    P["update_timeout_s"],
                ),
                (
                    "mlflow set + status",
                    [
                        D,
                        "mlflow",
                        "status",
                        "--workspace",
                        str(ws()),
                        "--uri",
                        f"http://127.0.0.1:{srv.port}",
                    ],
                    P["update_timeout_s"],
                ),
            ):
                rc, o = lib.sh(argv, env=env, timeout=limit)
                why = judge_command(rc, o)
                if why:
                    lib.say(f"BAD {name} [{mode}]: {why}: {o.strip()[-200:]}")
                    hang += why == "it hung"
                    silent += why == "it failed silently"
                    tb += why.startswith("a traceback")
                if lib.sh([D, "--version"])[1].strip() != version:
                    changed += 1
            if (ws() / "env").exists() and not (ws() / "env" / "bin").exists():
                half_env += 1  # a folder that is neither absent nor a finished environment
            # tracking that loses its server must never stop the training
            data, pk = base_design(rep, f"net-{mode}")
            if pk is not None:
                lib.sh(
                    [D, "mlflow", "set", f"http://127.0.0.1:{srv.port}", "--workspace", str(ws())],
                    env=env,
                    timeout=60,
                )
                rc, o = lib.sh([D, "trials", "train", "--workspace", str(ws()), "--package", str(pk), "--data", data["path"],
                                "--target", "y", "--epochs", "2", "--json"], env=env, timeout=P["train_timeout_s"])  # fmt: skip
                if rc != 0:
                    blocked += 1
                    lib.say(f"BAD training with a lost MLflow server [{mode}]: {o.strip()[-300:]}")
                tb += lib.TRACE in o
                lib.sh([D, "mlflow", "off", "--workspace", str(ws())], env=env, timeout=60)
        finally:
            srv.close()
    metric("hung", hang)
    metric("silent", silent)
    metric("tracebacks", tb)
    metric("version_changed", changed)
    metric("half_env", half_env)
    metric("training_blocked", blocked)
    return finish("S13", rep)


# ------------------------------------------------------------------ S14: the clock jumps


def faketime_library(root: str = "/usr/lib64") -> Path | None:
    """The library of the package: in a folder `faketime/`, or straight in `root` (Fedora 45)."""
    names = ("faketime/libfaketime.so.1", "libfaketime.so.1")
    return next((p for p in (Path(root) / n for n in names) if p.is_file()), None)


def s14() -> int:
    P, rep = params(), lib.Report("S14")
    rc, o = lib.sh(
        ["env", "-u", "LD_LIBRARY_PATH", "dnf", "install", "-y", "libfaketime"], timeout=600
    )  # the bundle's libraries would break dnf
    lib_so = faketime_library() if rc == 0 else None
    if lib_so is None:
        print(f"SKIP libfaketime cannot be installed in the container: {o.strip()[-150:]}")
        return finish("S14", rep)
    data, pk = base_design(rep)
    if pk is None:
        return finish("S14", rep)
    clock = ws() / "faketime"
    clock.write_text("+0")
    env = {**os.environ, "LD_PRELOAD": str(lib_so), "FAKETIME_TIMESTAMP_FILE": str(clock),
           "FAKETIME_NO_CACHE": "1", "FAKETIME_DONT_RESET": "1"}  # fmt: skip
    log = ws() / "trial.log"
    proc = lib.spawn([D, "trials", "train", "--workspace", str(ws()), "--package", str(pk), "--data", data["path"],
                      "--target", "y", "--epochs", str(P["epochs"]), "--json"], env=env, log=str(log))  # fmt: skip
    for offset in P["jumps"].split(
        ","
    ):  # e.g. "+86400,-7200,+0": forward a day, back two hours, home
        time.sleep(P["step_s"])
        clock.write_text(offset.strip())
        lib.say(f"clock {offset}")
    try:
        proc.wait(timeout=P["timeout_s"])
    except subprocess.TimeoutExpired:
        lib.stop(proc, signal.SIGKILL, wait=15)
    finished = int(proc.returncode == 0)
    bad = []
    for d in trial_dirs():
        for f in (d / "trial.json",):
            bad += [f"{d.name}: {x}" for x in duration_problems(lib.read_json(f) or {})]
    for f in sorted(ws().glob("jobs/*.json")):
        bad += [f"{f.name}: {x}" for x in duration_problems(lib.read_json(f) or {})]
    for line in bad[:10]:
        lib.say(f"BAD {line}")
    status = [trial_status(d) for d in trial_dirs()]
    metric("finished", finished)
    metric("bad_durations", len(bad))
    metric("trials_succeeded", status.count("succeeded"))
    metric("tracebacks", count_tracebacks(log))
    return finish("S14", rep)


# ------------------------------------------------------------------ S15: six hours of MCP calls (soak)


def fd_count(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return 0


def s15() -> int:
    P, rep = params(), lib.Report("S15")
    data, _pk = base_design(rep)
    p, up = serve(["--token", TOKEN, "--max-jobs", "1"], P["mcp_port"], str(ws() / "serve.log"))
    try:
        if not rep.check("the MCP server starts", up, lib.slurp(ws() / "serve.log")[-300:]):
            return finish("S15", rep)
        lat: list[float] = []
        errs, jobs_failed, stop = [0], [0], threading.Event()
        lk = threading.Lock()
        tools = [
            ("dlnet_info", {}),
            ("dlnet_jobs", {}),
            ("dlnet_trials", {"limit": 20}),
            ("dlnet_zoo", {}),
        ]

        def worker(n: int):
            m = Mcp(P["mcp_port"], TOKEN)
            m.open()
            i = n
            while not stop.is_set():
                name, args = tools[i % len(tools)]
                t0 = time.time()
                st, text = m.tool(name, args, 60)
                with lk:
                    lat.append((time.time() - t0) * 1000)
                    errs[0] += st != 200 or not text
                i += 1
                stop.wait(P["interval_s"])

        def designer():
            m = Mcp(P["mcp_port"], TOKEN)
            m.open()
            k = 0
            while not stop.wait(P["design_every_s"]):
                k += 1
                st, text = m.tool("dlnet_design", {"data": os.path.relpath(data["path"], ws()), "target": "y",
                                                   "budget": "8s", "topk": 1, "name": f"soak-{k}", "wait": 120}, 240)  # fmt: skip
                bad = st != 200 or '"failed"' in text or lib.TRACE in text
                with lk:
                    jobs_failed[0] += bad

        threads = [
            threading.Thread(target=worker, args=(n,), daemon=True)
            for n in range(int(P["workers"]))
        ]
        threads.append(threading.Thread(target=designer, daemon=True))
        for t in threads:
            t.start()
        rss, fds, end = [], [], time.time() + P["duration_s"]
        warm = time.time() + min(300, P["duration_s"] * 0.1)
        while time.time() < end:
            time.sleep(min(30, max(1.0, P["duration_s"] / 60)))
            if time.time() > warm:
                rss.append(tree_rss_kb(p.pid))
                fds.append(fd_count(p.pid))
        stop.set()
        for t in threads:
            t.join(30)
        metric("rss_growth_pct", round(rss_growth_pct(rss), 2))
        metric("fd_growth", (fds[-1] - fds[0]) if len(fds) > 1 else 0)
        metric("api_p95_ms", round(percentile(lat, 95), 1))
        metric("errors", errs[0])
        metric("designs_failed", jobs_failed[0])
        metric("requests", len(lat))
        metric("tracebacks", count_tracebacks(ws() / "serve.log"))
    finally:
        lib.stop(p)
    return finish("S15", rep)


ROWS = {f"S{i}": globals()[f"s{i}"] for i in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15)}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in ROWS:
        print(f"usage: stress_rows.py {{{','.join(ROWS)}}}", file=sys.stderr)
        return 2
    ART.mkdir(parents=True, exist_ok=True)
    return ROWS[argv[1]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
