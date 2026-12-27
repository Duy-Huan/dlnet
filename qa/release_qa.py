#!/usr/bin/env python3
"""One command for the QA of the DLNet that is INSTALLED in the owner's Toolbx.

    python qa/release_qa.py [--level quick|standard|full] [--resume] [--container ai-agents]
                            [--no-update] [--agent] [--jobs N] [--ignore PATH] [--rpm PATH]

Stages, in this order, each with its own result and log (`<work>/logs/<stage>.log`):

  update      the only stage that may change the owner's install, and only through `dlnet update`
              and `dlnet env setup`. Refuses (with the names) while a DLNet process of the owner runs.
  checklist   the checklist matrix is whole (qa/checklist_gen.py)
  matrix      qa/matrix/run_matrix.py --target installed
  regression  the regression scenarios (qa/scenarios/REG-*) on the installed product
  stress      qa/stress/run_stress.py (fresh containers with the same release package)
  gpu         design, kill + resume, study on the real GPU (the owner's ~/.dlnet/gpu, read only)
  agent       one real experiment by an AI agent (`--agent` only: it costs the owner's quota)
  report      results.json, summary.md, checklist.md in qa/reports/<version>/

Every stage but `update` and `report` runs in a scratch folder of the container (own HOME, workspace,
registry, config folders, free ports) and is wrapped by a before/after check of the owner's package
and files (qa/guard.py): a difference is a FAIL. One run at a time per container (a lock). A stopped
run is resumed with `--resume`. The verdict (`stable` / `not stable`) is `qa/results.py: verdict`,
a fixed rule with no command-line option. Procedure: qa/PROCESS.md, skill `release-qa`.
Standard library only; exit 0 = every stage passed, 1 = a FAIL, 3 = refused (a process of the owner
runs, another run holds the lock) or BLOCKED by the environment.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for sub in ("", "matrix", "stress"):
    sys.path.insert(0, str(HERE / sub) if sub else str(HERE))
import checklist_gen
import guard
import results as qres
import run_matrix as rm
import run_scenarios as rs

CACHE = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "dlnet-release-qa"
EXIT_REFUSED = 3

# What each level runs. `minutes`: quick is measured, standard and full are planned (qa/PROCESS.md).
LEVELS: dict[str, dict] = {
    "quick": {
        "groups": "CLI,START,MCP,CLIENT", "sample": 0, "stress": "S3,S6", "long": False,
        "gpu": ("design",), "minutes": 25,
    },
    "standard": {
        "groups": "CLI,START,MCP,CLIENT,OPS,EO,DD,RES,RES2,NET,UI,J,UPG,LC,FLOW,RB", "sample": 60,
        "stress": "S1,S3,S4,S5,S6,S7,S9,S11,S12,S13", "long": False, "gpu": ("design", "resume", "study", "pack"),
        "minutes": 90,
    },
    "full": {
        "groups": "", "sample": 0, "stress": "S1,S2,S3,S4,S5,S6,S7,S8,S9,S10,S11,S12,S13,S14", "long": True,
        "gpu": ("design", "resume", "study", "pack"), "minutes": 300,
    },
}  # fmt: skip
SEED = 20261224  # the PW sample of `standard`: printed in the report, so a run can be repeated
UPDATE_COMMANDS = {  # the ONLY commands that may change the owner's install
    "check": "dlnet update --check --json",
    "apply": "dlnet update --yes",
    "env": "dlnet env setup",
    "doctor": "dlnet doctor",
}
DONE = (
    qres.PASS,
    qres.FAIL,
    qres.SKIPPED,
    qres.NOT_RUN,
)  # a stage in one of these is not run again on --resume


# ------------------------------------------------------------------ the container


class Box:
    """The container that holds the owner's DLNet. Everything goes through `podman exec`; a script is
    audited first (no package change, no sudo, no kill by pattern, no write outside the scratch folder)."""

    def __init__(self, name: str, run=None, account: guard.Account | None = None):
        self.name, self._run, self.account = name, run, account

    @property
    def run(self):
        return self._run or rs.sh  # looked up late, so a test can replace rs.sh

    def argv(self, script: str) -> list[str]:
        """Every exec runs as the owner (not the root of `podman exec`), in their home."""
        return guard.exec_argv(self.name, self.account, script)

    def sh(self, script: str, timeout: int = 300) -> tuple[int, str]:
        guard.check_script(script)
        return self.run(self.argv(script), timeout)

    def owner_cmd(self, key: str, timeout: int, env: str = "") -> tuple[int, str]:
        """One of UPDATE_COMMANDS, nothing else: the update stage's only way to change the install."""
        cmd = UPDATE_COMMANDS[key]  # KeyError = a command nobody allowed
        return self.run(self.argv(f"{env}{cmd}"), timeout)


# ------------------------------------------------------------------ state


@dataclass
class StageResult:
    state: str
    reason: str = ""
    rows: list[qres.Row] = field(default_factory=list)


class State:
    """`<work>/state.json`: what each stage did, so a stopped run can be resumed."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"run": {}, "stages": {}, "rows": {}}
        if path.is_file():
            self.data = json.loads(path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)  # atomic: a kill never leaves half a file

    def stage_state(self, name: str) -> str:
        return self.data["stages"].get(name, {}).get("state", "")

    def put(self, name: str, res: StageResult, seconds: float, log: str) -> None:
        self.data["stages"][name] = {"name": name, "state": res.state, "seconds": round(seconds, 1),
                                     "reason": res.reason, "log": log}  # fmt: skip
        self.data["rows"][name] = [asdict(r) for r in res.rows]
        self.save()

    def stages(self) -> list[qres.Stage]:
        order = {n: i for i, n in enumerate(qres.STAGES)}
        got = sorted(self.data["stages"].values(), key=lambda s: order.get(s["name"], 99))
        return [qres.Stage(**s) for s in got]

    def rows(self) -> list[qres.Row]:
        return [qres.Row(**r) for name in qres.STAGES for r in self.data["rows"].get(name, [])]


# ------------------------------------------------------------------ context


@dataclass
class Ctx:
    args: argparse.Namespace
    box: Box
    work: Path
    state: State
    plan: dict
    version: str = ""
    rpm: Path | None = None
    log_file: Path | None = None

    @property
    def ignore(self) -> list[str]:
        """`--ignore` plus the paths found to change by themselves (kept in the state, so a resumed
        run has them too)."""
        return [*self.args.ignore, *self.state.data["run"].get("noise", [])]

    def say(self, text: str) -> None:
        print(text, flush=True)
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")

    def child(self, cmd: list[str], timeout: int) -> tuple[int, str]:
        """A runner of this repository as a child process, niced, its output into the stage log."""
        self.say("$ " + " ".join(cmd))
        full = ["nice", "-n", "10", *cmd] if shutil.which("nice") else cmd
        # streamed line by line into the stage log, so `tail -f` shows progress; on a timeout only
        # the process group this call started is killed, by PID
        proc = subprocess.Popen(
            full,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        timer = threading.Timer(timeout, lambda: os.killpg(proc.pid, signal.SIGKILL))
        timer.start()
        lines: list[str] = []
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                self.say(line.rstrip("\n"))
            rc = proc.wait()
        finally:
            timed_out = not timer.is_alive()
            timer.cancel()
        out = "".join(lines)
        if timed_out:
            rc, out = 124, out + f"\n[timeout after {timeout}s]"
            self.say(f"[timeout after {timeout}s]")
        return rc, out


def default_jobs(cpus: int | None = None) -> int:
    """At most half of the cores for the owner's machine (each job may use two): cpus // 4, 1..4."""
    return max(1, min(4, (cpus or os.cpu_count() or 2) // 4))


def installed_version(box: Box) -> str:
    rc, out = box.sh("dlnet --version", 120)
    m = re.search(r"(\d+\.\d+\.\d+)", out)
    return m.group(1) if rc == 0 and m else ""


# ------------------------------------------------------------------ guard window


def snapshot(box: Box) -> dict[str, str]:
    rc, out = box.sh(guard.snapshot_script(), 300)
    if rc not in (0, 1):
        raise RuntimeError(f"cannot snapshot the owner's files (exit {rc}): {out[-300:]}")
    return guard.parse_snapshot(out)


def watched_extra(ctx: Ctx) -> tuple[str, ...]:
    """The owner's own login folders (CLAUDE_CONFIG_DIR, CODEX_HOME) when they lie in the home."""
    rc, out = ctx.box.sh(
        'printf "%s\\n%s\\n%s" "$HOME" "${CLAUDE_CONFIG_DIR:-}" "${CODEX_HOME:-}"', 60
    )
    if rc != 0:  # the box answered badly: only the fixed paths are watched
        return ()
    home, *dirs = (out.split("\n") + ["", ""])[:3]
    return tuple(guard.home_relative(dirs, home.strip()))


def guarded(ctx: Ctx, name: str, fn) -> StageResult:
    """Run a stage between two snapshots of the owner's package and files. A change in a path that
    DLNet or a row can write (or that has `dlnet` in its name) is a FAIL; a change by another
    program of the owner is only listed in the report."""
    before = snapshot(ctx.box)
    res = fn(ctx)
    diffs, other = guard.compare_split(
        before, snapshot(ctx.box), tuple(ctx.ignore), watched_extra(ctx)
    )
    note = f"; {len(other)} changed by other programs (listed, not counted)" if other else ""
    row = qres.Row(f"GUARD-{name}", qres.PASS if not diffs else qres.FAIL, 0.0,
                   (f"{len(before)} entries unchanged" if not diffs else "the stage changed the owner's machine: " + "; ".join(diffs[:8])) + note,
                   name, guard.other_metrics(other) if other else {})  # fmt: skip
    res.rows.append(row)
    if diffs:
        res.state = qres.FAIL
        res.reason = (res.reason + "; " if res.reason else "") + row.reason
    return res


NOISE_SECONDS = 30


def find_noise(box: Box, interval: int | None = None) -> tuple[list[str], list[str]]:
    """Two snapshots `interval` seconds apart with no QA running. A path that moved is noise (a
    running AI CLI writes its history): its folder (or the file) becomes an ignore. A path of
    DLNet's own state or a workspace is never ignored: it means a DLNet process of the owner works."""
    first = snapshot(box)
    time.sleep(NOISE_SECONDS if interval is None else interval)
    second = snapshot(box)
    noisy: set[str] = set()
    protected: list[str] = []
    for key in sorted(set(first) | set(second)):
        if key.startswith("#") or first.get(key) == second.get(key):
            continue
        if any(key == q or key.startswith(q + "/") for q in guard.PROTECTED):
            protected.append(key)
        else:
            noisy.add(key.rsplit("/", 1)[0] if "/" in key else key)
    return sorted(noisy), protected


# ------------------------------------------------------------------ net probe (outside DLNet)


def host_reachable(host: str, port: int = 443, timeout: float = 8.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def box_reachable(box: Box, host: str) -> bool:
    rc, _ = box.sh(f"timeout 8 bash -c '</dev/tcp/{host}/443'", 30)
    return rc == 0


# ------------------------------------------------------------------ stages


def stage_update(ctx: Ctx) -> StageResult:
    rows: list[qres.Row] = []
    old = installed_version(ctx.box)
    if not old:
        return StageResult(qres.FAIL, f"DLNet is not installed in {ctx.box.name}: nothing to test")
    ctx.state.data["run"]["previous_version"] = None  # set below, only when the version changes
    ctx.version = old
    if ctx.args.no_update:
        return StageResult(qres.SKIPPED, f"--no-update: testing {old} as it is")
    rc, out = ctx.box.sh(guard.owner_script(), 60)
    busy = guard.parse_owner_processes(out)
    if rc == 0 and busy:
        names = ", ".join(f"{p['kind']} (pid {p['pid']}, {p['command']})" for p in busy)
        return StageResult(qres.BLOCKED, f"refused: a DLNet process of the owner is running: {names}. "
                           "Stop it and run again with --resume.")  # fmt: skip
    t0 = time.time()
    rc, out = ctx.box.owner_cmd("check", 300)
    ctx.say(out)
    if rc == 2:
        down = [h for h in ("api.github.com", "github.com") if not box_reachable(ctx.box, h)]
        why = (f"environment: {', '.join(down)}:443 not reachable from the container (probe outside DLNet)"
               if down else "dlnet update --check could not look up the release although the network answers")  # fmt: skip
        rows.append(
            qres.Row(
                "UPDATE-check", qres.BLOCKED if down else qres.FAIL, time.time() - t0, why, "update"
            )
        )
        return StageResult(qres.BLOCKED if down else qres.FAIL, why + f"; went on with {old}", rows)
    rows.append(qres.Row("UPDATE-check", qres.PASS if rc in (0, 1) else qres.FAIL, time.time() - t0,
                         "a newer release exists" if rc == 1 else "up to date" if rc == 0 else f"exit {rc}", "update"))  # fmt: skip
    state, reason = qres.PASS, f"{old}: up to date"
    if rc == 1:
        t0 = time.time()
        rc2, out2 = ctx.box.owner_cmd("apply", 1800)
        ctx.say(out2)
        ctx.version = installed_version(ctx.box) or old
        if ctx.version != old:
            ctx.state.data["run"]["previous_version"] = old
        ok = rc2 == 0 and ctx.version != old
        rows.append(qres.Row("UPDATE-apply", qres.PASS if ok else qres.FAIL, time.time() - t0,
                             f"{old} -> {ctx.version}" if ok else f"exit {rc2}: {out2.strip()[-200:]}", "update"))  # fmt: skip
        state, reason = (
            (qres.PASS, f"{old} -> {ctx.version}")
            if ok
            else (qres.FAIL, f"dlnet update --yes failed: went on with {ctx.version}")
        )
        has_gpu, _ = ctx.box.sh('test -d "$HOME/.dlnet/gpu"', 30)
        if has_gpu == 0 and ok:
            t0 = time.time()
            rc3, out3 = ctx.box.owner_cmd("env", 3600)
            ctx.say(out3)
            rows.append(qres.Row("UPDATE-env-setup", qres.PASS if rc3 == 0 else qres.FAIL, time.time() - t0,
                                 "ok" if rc3 == 0 else f"exit {rc3}: {out3.strip()[-200:]}", "update"))  # fmt: skip
            if rc3:
                state, reason = qres.FAIL, "dlnet env setup failed"
    ctx.state.data["run"]["product_version"] = ctx.version
    # doctor reads the owner's real environment but keeps its smoke design in a scratch workspace
    before = snapshot(ctx.box)
    t0 = time.time()
    rc4, out4 = ctx.box.owner_cmd(
        "doctor",
        600,
        env=(
            "d=$(mktemp -d /tmp/dlnet-qa.XXXXXX); export DLNET_WORKSPACE=$d; "
            "trap 'rm -rf \"$d\"' EXIT; "
        ),
    )
    ctx.say(out4)
    diffs, _other = guard.compare_split(
        before, snapshot(ctx.box), tuple(ctx.ignore), watched_extra(ctx)
    )
    rows.append(qres.Row("UPDATE-doctor", qres.PASS if rc4 == 0 and not diffs else qres.FAIL, time.time() - t0,
                         ("all good" if rc4 == 0 else f"exit {rc4}: {out4.strip()[-200:]}") + (f"; changed: {'; '.join(diffs[:5])}" if diffs else ""), "update"))  # fmt: skip
    if rc4 or diffs:
        state, reason = qres.FAIL, reason + "; doctor reported a problem"
    return StageResult(state, reason, rows)


def check_noise(ctx: Ctx) -> str:
    """Before the first stage: which paths change by themselves. Returns a refusal text ("" = fine).
    A resumed run keeps the noise it found (it is in the state file)."""
    if "noise" in ctx.state.data["run"]:
        return ""
    noisy, protected = find_noise(ctx.box)
    if protected:
        return (
            f"refused: {', '.join(protected[:4])} changes while no QA runs: a DLNet process of yours "
            "is working (a dashboard, a training or an agent). Stop it, then run with --resume."
        )
    ctx.state.data["run"]["noise"] = noisy
    ctx.state.save()
    return ""


def stage_checklist(ctx: Ctx) -> StageResult:
    bad = checklist_gen.problems()
    gaps = checklist_gen.gaps()
    fresh = (
        checklist_gen.OUT.is_file()
        and checklist_gen.OUT.read_text(encoding="utf-8") == checklist_gen.render()
    )
    rows = [
        qres.Row("CHECKLIST-spec", qres.PASS if not bad else qres.FAIL, 0.0, "; ".join(bad[:5]) or f"{len(checklist_gen.ROWS)} rows, every id exists", "checklist"),
        qres.Row("CHECKLIST-fresh", qres.PASS if fresh else qres.FAIL, 0.0, "qa/checklist.md is current" if fresh else "qa/checklist.md is stale: python qa/checklist_gen.py --write", "checklist"),
        qres.Row("CHECKLIST-gaps", qres.PASS if len(gaps) <= checklist_gen.MAX_GAPS else qres.FAIL, 0.0, f"{len(gaps)} gaps (at most {checklist_gen.MAX_GAPS})", "checklist"),
    ]  # fmt: skip
    return StageResult(qres.stage_state(rows), "", rows)


def matrix_cmd(ctx: Ctx, rows_json: Path) -> list[str]:
    p = ctx.plan
    cmd = [sys.executable, str(HERE / "matrix" / "run_matrix.py"), "--target", "installed",
           "--container", ctx.box.name, "--jobs", str(ctx.args.jobs), "--results-json", str(rows_json),
           "--report-dir", str(ctx.work / "matrix"), "--seed", str(SEED)]  # fmt: skip
    if p["groups"]:
        cmd += ["--group", p["groups"]]
    if p["sample"]:
        cmd += ["--sample", str(p["sample"])]
    if ctx.rpm:
        cmd += ["--rpm", str(ctx.rpm)]
    for ig in ctx.ignore:
        cmd += ["--ignore", ig]
    if ctx.box.account is not None:
        cmd += ["--user", ctx.box.account.name]
    if ctx.args.agent:
        cmd += ["--agent"]
    return cmd


def read_rows(path: Path, stage: str) -> list[qres.Row]:
    if not path.is_file():
        return []
    out = []
    for r in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        out.append(
            qres.Row(
                r["id"],
                r["state"],
                float(r.get("seconds", 0)),
                r.get("reason", ""),
                stage,
                r.get("metrics", {}),
            )
        )
    return out


def stage_matrix(ctx: Ctx) -> StageResult:
    rows_json = ctx.work / "matrix-rows.json"
    rows_json.unlink(missing_ok=True)
    rc, out = ctx.child(matrix_cmd(ctx, rows_json), 6 * 3600)
    rows = read_rows(rows_json, "matrix")
    if not rows:
        return StageResult(
            qres.FAIL, f"the matrix runner produced no rows (exit {rc}): {out.strip()[-300:]}"
        )
    return StageResult(
        qres.stage_state(rows),
        f"{sum(r.state == qres.PASS for r in rows)}/{len(rows)} rows passed",
        rows,
    )


def reg_scenario(sc: rs.Scenario) -> dict:
    """A scenario of qa/scenarios as a row of the matrix, so the matrix runner's machinery runs it."""
    return {"id": sc.id, "group": "REG", "tier": "automated", "title": sc.title, "needs": [],
            "isolated": False, "serial": False, "image": None, "timeout": sc.timeout, "steps": sc.steps,
            "expect": sc.expect, "cleanup": sc.cleanup, "pending": None, "reason": "", "human_steps": ""}  # fmt: skip


def run_scenario_dicts(
    ctx: Ctx, stage: str, scs: list[dict], probes: dict[str, str], env: dict[str, str] | None = None
) -> list[qres.Row]:
    """Run scenario dicts on the installed product with the matrix runner's own engine (scratch
    HOME, audit, shell guards, BLOCKED probe), in this process."""
    t = rm.InstalledTarget(ctx.box.name, account=ctx.box.account)
    rows: list[qres.Row] = []
    try:
        t.start({})
        t.upload(rm.SUPPORT_DIR, t.support_in)
        t.upload(rm.HERE / "inventory.json", f"{t.support_in}/inventory.json")
        _, rh = t.exec('printf %s "$HOME"', 60)
        rctx = {
            "pkgs": {"rpm": ctx.rpm} if ctx.rpm else {},
            "agent": ctx.args.agent,
            "env": {**rm.login_dirs(t), **(env or {})},
            "upgrade_from": None,
            "real_home": rh.strip(),
        }
        art = ctx.work / "artifacts" / stage
        for sc in scs:
            need = [n for n in sc.get("needs", []) if n in probes]
            skip = ""
            for n in need:
                rc, _ = t.exec(probes[n] + " >/dev/null 2>&1", 60)
                if rc:
                    skip = f"{n} is not available in the installed product"
            if skip:
                rows.append(qres.Row(sc["id"], qres.SKIPPED, 0.0, skip, stage))
                continue
            sc = {**sc, "needs": [n for n in sc.get("needs", []) if n not in probes and n != "rpm"]}
            o = rm.run_scenario(sc, t, rctx, {}, art)
            row = rm.to_row(o, stage)
            rows.append(qres.Row(**row))
    finally:
        t.stop()
    return rows


def stage_regression(ctx: Ctx) -> StageResult:
    scs = [reg_scenario(s) for s in rs.load_scenarios() if s.id.startswith("REG-")]
    needs = {s.id: s for s in rs.load_scenarios()}
    for d in scs:
        d["needs"] = list(needs[d["id"]].needs)
    rows = run_scenario_dicts(ctx, "regression", scs, rs.PROBES)
    return StageResult(
        qres.stage_state(rows),
        f"{sum(r.state == qres.PASS for r in rows)}/{len(rows)} regression scenarios passed",
        rows,
    )


def release_rpm(ctx: Ctx) -> tuple[Path | None, str]:
    """The release package of the installed version (for the rows that run in fresh containers):
    --rpm, the cache, or a download. (None, reason) when it cannot be had."""
    if ctx.args.rpm:
        return ctx.args.rpm, ""
    name = f"DLNet-{ctx.version}-linux-x64.rpm"
    cached = CACHE / name
    if cached.is_file():
        return cached, ""
    CACHE.mkdir(parents=True, exist_ok=True)
    got = rm.download_assets(ctx.version, CACHE)
    if "rpm" in got and got["rpm"].is_file():
        return got["rpm"], ""
    return None, f"no release package for {ctx.version}: " + (
        "api.github.com:443 is not reachable (probe outside DLNet)"
        if not host_reachable("api.github.com")
        else "the download failed"
    )


def stage_stress(ctx: Ctx) -> StageResult:
    p = ctx.plan
    rpm, why = release_rpm(ctx)
    if rpm is None:
        blocked = not host_reachable("api.github.com")
        return StageResult(qres.BLOCKED if blocked else qres.FAIL, why)
    rows_json = ctx.work / "stress-rows.json"
    rows_json.unlink(missing_ok=True)
    cmd = [sys.executable, str(HERE / "stress" / "run_stress.py"), "--rpm", str(rpm), "--version", ctx.version,
           "--select", p["stress"], "--report-dir", str(ctx.work / "stress"), "--results-json", str(rows_json)]  # fmt: skip
    if p["long"]:
        cmd += ["--long"]
        if ctx.box.sh('test -d "$HOME/.dlnet/gpu"', 30)[0] == 0:
            cmd += ["--gpu"]  # S10 needs the owner's GPU in a throwaway container
        if ctx.args.soak:
            cmd[cmd.index("--select") + 1] += ",S15"
            cmd += ["--soak"]
    rc, out = ctx.child(cmd, 12 * 3600)
    rows = read_rows(rows_json, "stress")
    if not rows:
        return StageResult(
            qres.FAIL, f"the stress runner produced no rows (exit {rc}): {out.strip()[-300:]}"
        )
    return StageResult(
        qres.stage_state(rows),
        f"{sum(r.state == qres.PASS for r in rows)}/{len(rows)} rows passed",
        rows,
    )


def gpu_scenarios(modes: tuple[str, ...]) -> list[dict]:
    link = 'mkdir -p "$HOME/.dlnet" && ln -s "$REAL_HOME/.dlnet/gpu" "$HOME/.dlnet/gpu"\n'
    out = []
    for m in modes:
        out.append({"id": f"GPU-{m}", "group": "GPU", "tier": "automated", "title": f"GPU: {m}", "needs": [], "isolated": False,
                    "serial": False, "image": None, "timeout": 3600, "pending": None, "reason": "", "human_steps": "", "cleanup": "",
                    "steps": link + f'dlnet run-script "$SUPPORT/gpu_stage.py" {m}', "expect": ["exit 0", "stdout contains: GPU DONE"]})  # fmt: skip
    return out


def stage_gpu(ctx: Ctx) -> StageResult:
    rc, _ = ctx.box.sh('test -d "$HOME/.dlnet/gpu"', 30)
    if rc:
        return StageResult(
            qres.SKIPPED,
            "the owner has no GPU environment (~/.dlnet/gpu): run `dlnet env setup` on a machine with a GPU",
        )
    rows = run_scenario_dicts(ctx, "gpu", gpu_scenarios(ctx.plan["gpu"]), {})
    if rows and all(r.state == qres.SKIPPED for r in rows):
        return StageResult(
            qres.SKIPPED, "no GPU card is visible here (nvidia-smi lists none)", rows
        )
    return StageResult(
        qres.stage_state(rows),
        f"{sum(r.state == qres.PASS for r in rows)}/{len(rows)} GPU rows passed",
        rows,
    )


def agent_scenario() -> dict:
    return {"id": "AGENT-exp", "group": "AGENT", "tier": "automated", "title": "a real AI agent runs one experiment", "needs": [],
            "isolated": False, "serial": False, "image": None, "timeout": 3000, "pending": None, "reason": "", "human_steps": "",
            "cleanup": 'rm -f "$HOME/.claude/.credentials.json" "$HOME/.codex/auth.json"',
            "steps": 'dlnet run-script "$SUPPORT/agent_exp.py"', "expect": ["exit 0", "stdout contains: AGENT DONE"]}  # fmt: skip


def stage_agent(ctx: Ctx) -> StageResult:
    if not ctx.args.agent:
        return StageResult(qres.NOT_RUN, "needs --agent: it costs the owner's AI quota")
    rows = run_scenario_dicts(ctx, "agent", [agent_scenario()], {})
    return StageResult(
        qres.stage_state(rows) if rows[0].state != qres.NOT_RUN else qres.NOT_RUN,
        rows[0].reason,
        rows,
    )


STAGE_FUNCS = {"checklist": stage_checklist, "matrix": stage_matrix, "regression": stage_regression,
               "stress": stage_stress, "gpu": stage_gpu, "agent": stage_agent}  # fmt: skip


# ------------------------------------------------------------------ report


def host_info(box: Box) -> dict:
    _, osr = box.sh("cat /etc/os-release", 30)
    _, cpus = box.sh("nproc", 30)
    _, mem = box.sh("grep MemTotal /proc/meminfo", 30)
    _, gpu = box.sh("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1", 30)
    kb = re.search(r"(\d+)", mem)
    return qres.host_facts(
        osr,
        int(cpus.strip()) if cpus.strip().isdigit() else None,
        int(kb.group(1)) if kb else 0,
        gpu,
        non_root=box.account is None or box.account.non_root,
    )


def qa_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "qa"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return "unknown"
    return (head or "unknown") + ("-dirty" if dirty else "")


def build_doc(ctx: Ctx, started: str) -> dict:
    run = qres.Run(
        id=ctx.state.data["run"].get("id", ""), level=ctx.args.level, started=started,
        finished=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        qa_commit=qa_commit(), product_version=ctx.version, product_build=installed_build(ctx.box),
        previous_version=ctx.state.data["run"].get("previous_version"), host=host_info(ctx.box),
        seed=SEED if ctx.plan["sample"] else None,
    )  # fmt: skip
    stages = [*ctx.state.stages(), qres.Stage("report", qres.PASS, 0.0, "this document")]
    for st in stages:
        st.log = (
            f"stages/{st.name}.log"  # relative to the report folder, never a path of this machine
        )
    return qres.make_doc(run, stages, ctx.state.rows())


def installed_build(box: Box) -> str:
    rc, out = box.sh("rpm -q dlnet --qf '%{VERSION}-%{RELEASE}' 2>/dev/null", 60)
    return out.strip() if rc == 0 else ""


def not_tested(rows: list[dict], most: int = 8) -> list[str]:
    """The rows that did not run, grouped by reason, so a gap is never a surprise."""
    out = ["## Not tested", ""]
    for state, head in (
        (qres.SKIPPED, "SKIPPED"),
        (qres.NOT_RUN, "NOT RUN (needs a person, the human tier, or a flag)"),
    ):
        groups: dict[str, list[str]] = {}
        for r in rows:
            if r["state"] == state:
                groups.setdefault(r["reason"] or "no reason given", []).append(r["id"])
        if not groups:
            if state == qres.SKIPPED:
                out += ["Nothing was skipped.", ""]
            continue
        out += [f"**{head}**", ""]
        for reason, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            more = f", and {len(ids) - most} more" if len(ids) > most else ""
            n = len(ids)
            out.append(
                f"- {reason} ({n} row{'s' if n != 1 else ''}): {', '.join(ids[:most])}{more}"
            )
        out.append("")
    return out


def other_changes(rows: list[dict]) -> list[str]:
    """The paths other programs of the owner changed during the run (never counted in the verdict)."""
    count, paths = 0, []
    for r in rows:
        m = r.get("metrics") or {}
        if m.get("other_changes"):
            count = max(count, m["other_changes"])
            paths += [p for p in m.get("other_paths", []) if p not in paths]
    if not count:
        return []
    return [
        "## Changed by other programs during the run", "",
        (f"{count} paths changed outside DLNet's own and the AI clients' files (the owner used the "
         f"desktop while the run went on). They do not touch the verdict. The first {len(paths[: guard.OTHER_SHOWN])}:"), "",
        *[f"- `{p}`" for p in paths[: guard.OTHER_SHOWN]], "",
    ]  # fmt: skip


def render_summary(doc: dict, ctx_level: str, plan: dict, noise=(), ignored=()) -> str:
    v = doc["verdict"]
    run = doc["run"]
    lines = [
        "<!-- release-qa: generated by qa/release_qa.py; do not edit -->",
        f"# QA summary - DLNet {run['product_version']}", "",
        f"**Verdict: {v['state']}.** " + ("Missing:" if v["missing"] else ""), "",
        *[f"- {m}" for m in v["missing"]], "",
        ("The rule is `verdict()` in `qa/results.py`: stable only if no row FAILed, nothing is BLOCKED, "
         "the checklist, matrix, regression, stress, GPU and agent stages passed, and the long stress rows S2 and S8 ran and passed."), "",
        "## Run", "",
        f"- level `{ctx_level}`, started {run['started']}, finished {run['finished']}",
        f"- product {run['product_version']} (build {run['product_build'] or '?'}), previous version {run['previous_version'] or 'none'}",
        f"- QA tools at commit {run['qa_commit']}; sampling seed {run['seed'] if run['seed'] is not None else 'none (all rows)'}",
        f"- host: {run['host']['os']}, kernel {run['host']['kernel']}, {run['host']['cpus']} CPUs, {run['host']['memory_gb']} GB, GPU {run['host']['gpu']}", "",
        "## Stages", "", "| Stage | Result | Seconds | Detail |", "|---|---|---|---|",
    ]  # fmt: skip
    for s in doc["stages"]:
        lines.append(
            f"| {s['name']} | {s['state']} | {s['seconds']:.0f} | {s['reason'].replace('|', '/')[:200]} |"
        )
    counts: dict[str, int] = {}
    for r in doc["rows"]:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    lines += [
        "",
        "## Rows",
        "",
        ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "no rows",
        "",
    ]
    bad = [r for r in doc["rows"] if r["state"] in (qres.FAIL, qres.BLOCKED)]
    if bad:
        lines += ["### FAIL and BLOCKED", "", "| Row | State | Detail |", "|---|---|---|"]
        lines += [
            f"| {r['id']} | {r['state']} | {r['reason'].replace('|', '/')[:240]} |" for r in bad
        ]
        lines.append("")
    lines += not_tested(doc["rows"])
    lines += other_changes(doc["rows"])
    if noise or ignored:
        lines += [
            "## Paths that change by themselves", "",
            ("Each path below changes by itself while no QA runs (or you named it with `--ignore`), "
             "so the guards ignore it. DLNet's own folders are never listed here."), "",
            *[f"- `{p}`" for p in [*ignored, *noise]], "",
        ]  # fmt: skip
    lines += [
        "Files: `results.json` (every row), `checklist.md` (the checklist matrix filled from this run; human cells stay open), `stages/` (one log per stage).",
        "",
    ]
    return "\n".join(lines)


def stage_report(ctx: Ctx, started: str) -> StageResult:
    doc = build_doc(ctx, started)
    out = (ctx.args.reports or ROOT / "qa" / "reports") / (ctx.version or "unknown")
    out.mkdir(parents=True, exist_ok=True)
    scrub = qres.Scrubber.for_this_host(*box_identity(ctx.box))
    qres.write(out / "results.json", doc, scrub)
    (out / "checklist.md").write_text(
        scrub(checklist_gen.render(doc, f"QA checklist - DLNet {ctx.version}")), encoding="utf-8"
    )
    summary = out / "summary.md"
    target = (
        summary
        if not summary.is_file() or "release-qa:" in summary.read_text(encoding="utf-8")[:80]
        else out / "summary-release-qa.md"
    )
    target.write_text(
        scrub(
            render_summary(
                doc,
                ctx.args.level,
                ctx.plan,
                ctx.state.data["run"].get("noise", []),
                ctx.args.ignore,
            )
        ),
        encoding="utf-8",
    )
    logs = out / "stages"
    logs.mkdir(exist_ok=True)
    for f in (ctx.work / "logs").glob("*.log"):
        (logs / f.name).write_text(
            scrub(f.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
        )
    ctx.say(f"verdict: {doc['verdict']['state']}; report: {out}")
    return StageResult(qres.PASS, f"{target.name} written; verdict {doc['verdict']['state']}")


def box_identity(box: Box) -> tuple[str, ...]:
    _, out = box.sh('id -un; cat /proc/sys/kernel/hostname; printf %s "$HOME"', 30)
    return tuple(x.strip() for x in out.splitlines() if x.strip())


# ------------------------------------------------------------------ main


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--level", choices=list(LEVELS), default="quick")
    ap.add_argument(
        "--resume", action="store_true", help="continue the stopped run of this container"
    )
    ap.add_argument(
        "--restart", action="store_true", help="forget an unfinished run and start again"
    )
    ap.add_argument(
        "--container", default="ai-agents", help="the Toolbx container with the installed DLNet"
    )
    ap.add_argument(
        "--user",
        help="the container user to run as (default: you, when the container has that user)",
    )
    ap.add_argument(
        "--soak", action="store_true", help="also the six-hour MCP soak row (S15; full level only)"
    )
    ap.add_argument("--no-update", action="store_true", help="skip the update stage")
    ap.add_argument("--agent", action="store_true", help="run the agent stage (costs the AI quota)")
    ap.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="parallel matrix rows (default: cores // 4, at most half the cores)",
    )
    ap.add_argument(
        "--rpm",
        type=Path,
        help="the release rpm of the installed version (for the rows that run in fresh containers)",
    )
    ap.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="a path under HOME that changes by itself (listed in the report)",
    )
    ap.add_argument(
        "--reports", type=Path, help="where the report folders go (default: qa/reports)"
    )
    ap.add_argument(
        "--work", type=Path, help="state and logs (default: ~/.cache/dlnet-release-qa/<container>)"
    )
    return ap


def main(argv: list[str] | None = None, box: Box | None = None) -> int:
    args = parser().parse_args(argv)
    work = args.work or CACHE / re.sub(r"[^\w.-]", "_", args.container)
    lock = guard.ContainerLock(args.container)
    if not lock.acquire():
        print(
            f"refused: another QA run holds the lock for {args.container} ({lock.path})",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    try:
        if box is None:
            if not shutil.which("podman"):
                print("error: podman is not installed", file=sys.stderr)
                return 2
            try:
                account = guard.resolve_account(
                    lambda cmd, timeout=600: rs.sh(cmd, timeout),
                    args.container, args.user, getpass.getuser(),
                )  # fmt: skip
            except guard.AccountError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            box = Box(args.container, account=account)
        state = State(work / "state.json")
        unfinished = bool(state.data["stages"]) and state.stage_state("report") != qres.PASS
        if unfinished and not (args.resume or args.restart):
            print(
                f"an unfinished run exists in {work}: use --resume to continue it or --restart to forget it",
                file=sys.stderr,
            )
            return EXIT_REFUSED
        if args.restart or not args.resume or not unfinished:
            shutil.rmtree(work, ignore_errors=True)
            state = State(work / "state.json")
        (work / "logs").mkdir(parents=True, exist_ok=True)
        plan = LEVELS[args.level]
        ctx = Ctx(args, box, work, state, plan)
        started = state.data["run"].setdefault(
            "started", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        state.data["run"].setdefault("id", f"{datetime.date.today():%Y%m%d}-{args.level}")
        ctx.version = state.data["run"].get("product_version", "") or installed_version(box)

        def run_stage(name: str, note: str = "") -> StageResult:
            ctx.log_file = work / "logs" / f"{name}.log"
            ctx.say(f"[{name}] start{note}")
            t0 = time.time()
            try:
                if name == "update":
                    res = stage_update(ctx)
                elif name == "report":
                    res = stage_report(ctx, started)
                else:
                    if name == "matrix":
                        ctx.rpm, _ = release_rpm(ctx)  # for the rows that run in fresh containers
                    res = guarded(ctx, name, STAGE_FUNCS[name])
            except Exception as e:  # noqa: BLE001 - a crashed stage is a FAIL, the run goes on
                res = StageResult(qres.FAIL, f"the stage crashed: {type(e).__name__}: {e}")
            if name == "update":
                ctx.state.data["run"]["product_version"] = ctx.version
            state.put(name, res, time.time() - t0, str(ctx.log_file))
            ctx.say(f"[{name}] {res.state} in {time.time() - t0:.0f}s: {res.reason}")
            return res

        def refused(name: str) -> bool:
            st = state.data["stages"].get(name, {})
            return st.get("state") == qres.BLOCKED and st.get("reason", "").startswith("refused")

        why = check_noise(ctx)
        if why:
            print("stopped: " + why, file=sys.stderr)
            return EXIT_REFUSED
        body = ["update", *STAGE_FUNCS]
        for name in body:
            if (
                args.resume
                and state.stage_state(name) in DONE
                and not state.data["stages"][name]["reason"].startswith("the stage crashed")
            ):
                ctx.say(f"[{name}] already {state.stage_state(name)}: skipped on --resume")
                continue
            res = run_stage(name)
            if refused(name):
                print("stopped: " + res.reason, file=sys.stderr)
                return EXIT_REFUSED
        # a BLOCKED stage (the environment, not the product) gets one more try at the end of the run
        for name in body:
            if state.stage_state(name) == qres.BLOCKED:
                run_stage(name, " (again: it was blocked by the environment)")
        run_stage("report")
        states = [state.stage_state(n) for n in body]
        if qres.FAIL in states:  # a FAIL is never hidden by a BLOCKED
            return 1
        return EXIT_REFUSED if qres.BLOCKED in states else 0
    finally:
        lock.release()


if __name__ == "__main__":  # pragma: no cover - script entry
    sys.exit(main())
