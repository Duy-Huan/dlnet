"""Stress the INSTALLED product (the release rpm in a clean Fedora container), v2.10.0 QA.

    python qa/stress/run_stress.py --rpm dist/DLNet-2.10.0-linux-x64.rpm --version 2.10.0 --target container
    python qa/stress/run_stress.py --version 2.10.0 --select S3,S6          # cheap rows
    python qa/stress/run_stress.py --version 2.10.0 --long --duration 600   # S2 and S8 shortened
    python qa/stress/run_stress.py --dry-run                                # list S1..S8 + thresholds

Every row runs in its own throwaway container (so a memory limit, a small tmpfs or a killed
process never touches another row). The container, the package and every temp directory are
removed afterwards, also after a failure. Only the `container` target exists: the Toolbx
container `ai-agents` is never used.

The rows themselves are `support/stress_rows.py`, run inside the container on the bundled Python
(`dlnet run-script`). A row prints `METRIC name=value`, `BAD ...` and a final `Sn DONE ...`;
this runner compares the metrics with `thresholds.yaml` (keys ending in `_max` / `_min` are
limits, the others are parameters of the row) and writes `qa/reports/<version>/stress.md`.

S2 and S8 take hours: they are marked `long` and only run with `--long`.
Standard library only. Exit code 1 when a selected row FAILs, 2 for a usage or setup error.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "qa"))
sys.path.insert(0, str(ROOT / "qa" / "matrix"))
import run_matrix as rm
import run_scenarios as rsc

ContainerTarget = rm.ContainerTarget
THRESHOLDS = HERE / "thresholds.yaml"
RELEASES_DIR = ROOT / "docs" / "releases"
SUPPORT_DIR = HERE / "support"
SUPPORT_IN = "/tmp/dlnet-stress-support"
MATRIX_SUPPORT_IN = rm.SUPPORT_IN
DASHBOARD_PORT = 8780  # the 2.10 defaults (dlnet/ports.py)
MCP_PORT = 8781
IMAGE = rm.IMAGES["fedora"]


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    long: bool = False
    soak: bool = False  # hours of load: only with --soak
    gpu: bool = False  # needs a GPU in the container: only with --gpu


SCENARIOS = [
    Scenario("S1", "8 designs + 8 trials in parallel (MCP HTTP + dashboard)"),
    Scenario("S2", "dashboard, 3 tabs polling continuously", long=True),
    Scenario("S3", "200 concurrent read-only MCP calls, some with a wrong token"),
    Scenario("S4", "large data under a memory limit (tabular 1M rows, HSI 512x512x200)"),
    Scenario("S5", "random SIGKILL on a trial, resume each time"),
    Scenario("S6", "disk full and read-only workspace mid-run"),
    Scenario("S7", "update chain N-2 -> N-1 -> N with the workspace usable after each step"),
    Scenario("S8", "long design budget on HSI: checkpoints, memory, verdict", long=True),
    Scenario("S9", "1000 trials and 200 runs in one workspace: lists, dashboard, MCP"),
    Scenario("S10", "GPU memory taken by another process", gpu=True),
    Scenario("S11", "concurrent merges in one project: the lock, no corruption"),
    Scenario("S12", "every state file truncated, one at a time"),
    Scenario("S13", "the network goes away during update, env setup and MLflow tracking"),
    Scenario("S14", "the clock jumps forward and back during a trial"),
    Scenario("S15", "six hours of MCP calls with a design every 30 minutes", soak=True),
]
BY_ID = {s.id: s for s in SCENARIOS}


@dataclass
class Outcome:
    scenario: Scenario
    status: str  # PASS | FAIL | SKIPPED | NOT RUN
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    tail: str = ""
    log: str = ""
    seconds: float = 0.0


# ------------------------------------------------------------------ thresholds

Scalar = int | float | bool | str


def _scalar(text: str) -> Scalar:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_thresholds(text: str) -> dict[str, dict[str, Scalar]]:
    """`Sn:` sections of indented `key: value` lines; `#` starts a comment (outside quotes)."""
    out: dict[str, dict[str, Scalar]] = {}
    section: dict[str, Scalar] | None = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r"\s+#.*$|^#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        if not raw[0].isspace():
            if not line.endswith(":"):
                raise ValueError(f"line {n}: not a section header `Sn:`: {raw!r}")
            name = line[:-1].strip()
            if name in out:
                raise ValueError(f"line {n}: duplicate section {name}")
            section = out[name] = {}
            continue
        if section is None:
            raise ValueError(f"line {n}: key outside a section: {raw!r}")
        key, sep, value = line.strip().partition(":")
        if not sep or not value.strip():
            raise ValueError(f"line {n}: not `key: value`: {raw!r}")
        if key in section:
            raise ValueError(f"line {n}: duplicate key {key}")
        section[key] = _scalar(value)
    return out


def load_thresholds(path: Path = THRESHOLDS) -> dict[str, dict[str, Scalar]]:
    return parse_thresholds(path.read_text(encoding="utf-8"))


def split_limits(section: dict[str, Scalar]) -> tuple[dict, dict]:
    """(parameters of the row, pass/fail limits) of one section."""
    params = {k: v for k, v in section.items() if not k.endswith(("_max", "_min"))}
    limits = {k: v for k, v in section.items() if k.endswith(("_max", "_min"))}
    return params, limits


def effective_params(sid: str, section: dict, duration: int | None, memory: str | None) -> dict:
    """The row's parameters with the command-line overrides (--duration, --memory) applied."""
    params, _ = split_limits(section)
    if duration is not None:
        if sid == "S2":
            params["duration_s"] = duration
        if sid == "S8":
            params["budget_s"] = duration
        if sid == "S15":
            params["duration_s"] = duration
    if memory and sid == "S4":
        params["memory"] = memory
    return params


def params_json(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


# ------------------------------------------------------------------ selection and verdict


def select_scenarios(select: str | None) -> list[Scenario]:
    if not select:
        return list(SCENARIOS)
    ids = {i.strip().upper() for i in select.split(",") if i.strip()}
    unknown = ids - set(BY_ID)
    if unknown:
        raise ValueError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
    return [s for s in SCENARIOS if s.id in ids]


def parse_markers(out: str) -> tuple[dict[str, float | str], list[str], bool]:
    """(metrics, BAD lines, whether the final `Sn DONE` line was printed)."""
    metrics: dict[str, float | str] = {}
    bad: list[str] = []
    done = False
    for line in out.splitlines():
        line = line.strip()
        m = re.fullmatch(r"METRIC (\w+)=(.*)", line)
        if m:
            v = _scalar(m.group(2))
            metrics[m.group(1)] = v if isinstance(v, (int, float)) else str(v)
        elif line.startswith("BAD "):
            bad.append(line[4:])
        elif re.fullmatch(r"S\d+ DONE .*", line):
            done = True
    return metrics, bad, done


def skip_reason(out: str) -> str:
    """A row that cannot run here says so with a line `SKIP <why>`: SKIPPED with that reason."""
    m = re.search(r"^SKIP (.+)$", out, re.MULTILINE)
    return m.group(1).strip() if m else ""


def judge(
    limits: dict, metrics: dict, bad: list[str], done: bool, rc: int, out: str = ""
) -> tuple[str, list[str]]:
    why: list[str] = []
    if not done:
        tail = " | ".join(ln.strip() for ln in out.strip().splitlines()[-5:] if ln.strip())
        why.append(
            "the row did not finish (no `DONE` line)"
            + (f"; last output: {tail[-600:]}" if tail else "")
        )
    if rc not in (0, 1):  # exit 1 is a row with BAD lines, anything else is a crash or timeout
        why.append(f"exit code {rc}")
    for key, limit in limits.items():
        name, kind = key.rsplit("_", 1)
        if name not in metrics:
            why.append(f"{name}: metric not reported")
            continue
        val = metrics[name]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            why.append(f"{name}: not a number ({val!r})")
        elif kind == "max" and val > limit:
            why.append(f"{name} = {val:g} exceeds max {limit:g}")
        elif kind == "min" and val < limit:
            why.append(f"{name} = {val:g} is below min {limit:g}")
    why += bad
    return ("FAIL" if why else "PASS"), why


# ------------------------------------------------------------------ chain of releases


def chain_versions(version: str, releases: Path = RELEASES_DIR) -> tuple[str, str]:
    """(N-2, N-1): the two releases before `version`, from docs/releases/v<X>.md (numeric order)."""

    def key(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split("."))

    found = [
        m.group(1)
        for p in releases.glob("v*.md")
        if (m := re.fullmatch(r"v(\d+\.\d+\.\d+)\.md", p.name))
    ]
    before = sorted((v for v in found if key(v) < key(version)), key=key)
    if len(before) < 2:
        raise ValueError(f"the update chain needs two earlier releases before {version}")
    return before[-2], before[-1]


# ------------------------------------------------------------------ containers


def container_args(sid: str, params: dict, memory: str | None) -> list[str]:
    """Extra `podman run` arguments of a row: the memory limit (S4, or --memory) and the small
    tmpfs of the disk-full row (S6)."""
    args: list[str] = []
    mem = memory or (params.get("memory") if sid == "S4" else None)
    if mem:
        args += ["--memory", str(mem)]
    if sid == "S10":
        args += ["--device", "nvidia.com/gpu=all", "--security-opt", "label=disable"]
    if sid == "S6":
        args += ["--tmpfs", f"/stress-small:rw,mode=1777,size={params['disk_mb']}m"]
    return args


def run_row(
    sc: Scenario,
    section: dict,
    ctx: dict,
    pkgs: dict[str, Path],
    chain: list[Path],
    art_dir: Path,
) -> Outcome:
    params = effective_params(sc.id, section, ctx["duration"], ctx["memory"])
    _, limits = split_limits(section)
    params["dashboard_port"], params["mcp_port"] = DASHBOARD_PORT, MCP_PORT
    if sc.id == "S7":
        params["chain"] = versions_of(chain, ctx["version"])
        params["update_via"] = ctx["update_via"]
        params["step_timeout_s"] = 1800
    t = ContainerTarget(
        IMAGE, keep=ctx["keep"], run_args=container_args(sc.id, params, ctx["memory"])
    )
    t0 = time.time()
    try:
        # S7 installs the chain itself: it starts from the oldest release, never from N
        t.start(pkgs, install_rpm=sc.id != "S7")
        t.upload(SUPPORT_DIR, SUPPORT_IN)
        t.upload(rm.SUPPORT_DIR, MATRIX_SUPPORT_IN)
        for i, rpm in enumerate(chain):
            t.upload(rpm, f"/tmp/dlnet-chain-{i}.rpm")
        timeout = int(float(params.get("timeout_s", 3600))) + 600
        if sc.id in ("S2", "S8", "S15"):
            timeout = int(float(params.get("duration_s", params.get("budget_s", 7200)))) + 1800
        if sc.id == "S7":
            versions = params["chain"]
            rc, out = run_update_chain(
                t, versions, params["update_via"], int(params["step_timeout_s"])
            )
            return finish_row(sc, limits, rc, out, t0, art_dir, t)
        script = (
            f"export SUPPORT={MATRIX_SUPPORT_IN} STRESS_SUPPORT={SUPPORT_IN} "
            f"STRESS_PARAMS={shlex.quote(params_json(params))}\n"
            "export HOME=/tmp/stress-home DLNET_WORKSPACE=/tmp/stress-ws; "
            "mkdir -p $HOME $DLNET_WORKSPACE\n"
            f"dlnet run-script {SUPPORT_IN}/stress_rows.py {sc.id}"
        )
        rc, out = t.exec(script, timeout)
        return finish_row(sc, limits, rc, out, t0, art_dir, t)
    except (RuntimeError, OSError) as e:
        return Outcome(sc, "FAIL", f"cannot run the row: {e}", {}, str(e), str(e))
    finally:
        t.stop()


def finish_row(
    sc: Scenario, limits: dict, rc: int, out: str, t0: float, art_dir: Path, t
) -> Outcome:
    metrics, bad, done = parse_markers(out)
    skip = skip_reason(out)
    if skip:
        return Outcome(
            sc, "SKIPPED", skip, metrics, rsc.tail(out, 10), out, round(time.time() - t0, 1)
        )
    status, why = judge(limits, metrics, bad, done, rc, out)
    (art_dir / sc.id).mkdir(parents=True, exist_ok=True)
    t.download("/tmp/dlnet-stress-art/.", art_dir / sc.id)
    reason = f"{time.time() - t0:.0f}s" if status == "PASS" else "; ".join(why)
    return Outcome(sc, status, reason, metrics, rsc.tail(out, 25), out, round(time.time() - t0, 1))


def run_update_chain(t, versions: list[str], update_via: str, timeout: int) -> tuple[int, str]:
    """S7, driven from outside: an rpm upgrade replaces the Python a row would run on.

    Installs N-2, lets it write a workspace (the matrix's upgrade probe), then updates to N-1 and N;
    after each step the workspace must open (the probe's `check`) and `dlnet --version` must name the
    new release. The last step uses `dlnet update --yes` with `--update-via dlnet`, otherwise dnf.
    """
    out: list[str] = []
    state = {"failed": 0, "tb": 0}
    probe = f"dlnet run-script {MATRIX_SUPPORT_IN}/upgrade_probe.py"
    env = "export DLNET_WORKSPACE=/tmp/stress-ws HOME=/tmp/stress-ws/home; mkdir -p $HOME\n"

    def step(label: str, cmd: str) -> str:
        rc, o = t.exec(cmd, timeout)
        out.append(f"$ {label}\n{o}")
        state["tb"] += o.count("Traceback")
        if rc:
            state["failed"] += 1
            out.append(f"BAD {label} failed (exit {rc}): {o.strip()[-200:]}")
        return o

    step(f"install {versions[0]}", "dnf install -y /tmp/dlnet-chain-0.rpm")
    step(f"{versions[0]} writes a workspace", env + f"{probe} prepare /tmp/stress-ws")
    for i in (1, 2):
        label = f"update {versions[i - 1]} -> {versions[i]}"
        if update_via == "dlnet" and i == 2:
            step(label + " (dlnet update)", "dlnet update --yes")
        else:
            step(label + " (dnf)", f"dnf install -y /tmp/dlnet-chain-{i}.rpm")
        v = step("dlnet --version", "dlnet --version")
        if versions[i] not in v:
            state["failed"] += 1
            out.append(f"BAD after the update to {versions[i]} dlnet reports {v.strip()!r}")
        checked = step(
            f"workspace opens in {versions[i]}",
            env + f"UPG_WS=/tmp/stress-ws UPG_FROM={versions[i - 1]} {probe} check",
        )
        for line in checked.splitlines():
            if line.startswith("BAD "):
                state["failed"] += 1
                out.append(f"BAD step {i}: {line[4:]}")
    out.append(f"METRIC steps_failed={state['failed']}")
    out.append(f"METRIC tracebacks={state['tb']}")
    out.append(f"S7 DONE ok={6 - min(state['failed'], 6)} bad={state['failed']}")
    return 0, "\n".join(out)


# ------------------------------------------------------------------ report


def _cell(text: str, n: int = 220) -> str:
    return text.replace("|", "/").replace("\n", " ")[:n]


def render_report(
    results: list[Outcome], env: dict[str, str], version: str, target: str, date: str, th: dict
) -> str:
    kinds = ("PASS", "FAIL", "SKIPPED", "NOT RUN")
    counts = {k: sum(r.status == k for r in results) for k in kinds}
    lines = [
        f"# Stress run - DLNet {version} on {target}", "", f"Date: {date}  ",
        *[f"{k}: {v}  " for k, v in env.items()], "",
        "Totals: " + ", ".join(f"{v} {k}" for k, v in counts.items() if v), "",
        ("A row is PASS when it finished and every `_max` / `_min` limit of "
         "`qa/stress/thresholds.yaml` held; the limits are listed with the measurements below."), "",
        "| ID | Long | Result | Detail |", "|---|---|---|---|",
    ]  # fmt: skip
    for r in results:
        lines.append(
            f"| {r.scenario.id} | {'yes' if r.scenario.long else ''} | {r.status} | {_cell(r.reason)} |"
        )
    lines += ["", "## Thresholds and measurements", ""]
    for r in results:
        params, limits = split_limits(th.get(r.scenario.id, {}))
        lines.append(f"### {r.scenario.id}: {r.scenario.title}")
        lines.append("")
        lines.append("- parameters: " + (", ".join(f"{k}={v}" for k, v in params.items()) or "-"))
        lines.append("- limits: " + (", ".join(f"{k}={v}" for k, v in limits.items()) or "-"))
        lines.append("- measured: " + (", ".join(f"{k}={v}" for k, v in r.metrics.items()) or "-"))
        lines.append("")
    for r in results:
        if r.status == "FAIL":
            lines += [f"## FAIL {r.scenario.id}: {r.scenario.title}", "", f"Reason: {r.reason}", "",
                      "```", r.tail, "```", ""]  # fmt: skip
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rpm", type=Path, help="local rpm of the version under test")
    ap.add_argument("--version", help="the version under test (downloads its rpm without --rpm)")
    ap.add_argument("--target", choices=["container"], default="container")
    ap.add_argument("--select", help="comma-separated rows, e.g. S1,S4")
    ap.add_argument("--long", action="store_true", help="also run the long rows (S2, S8)")
    ap.add_argument("--soak", action="store_true", help="also run the soak row (S15, six hours)")
    ap.add_argument("--gpu", action="store_true", help="also run the rows that need a GPU (S10)")
    ap.add_argument("--duration", type=int, help="seconds: shortens S2, S15 and the S8 budget")
    ap.add_argument("--memory", help="memory limit of the containers (S4 default: thresholds.yaml)")
    ap.add_argument("--update-via", choices=["dnf", "dlnet"], default="dnf",
                    help="S7: how the last step updates (dlnet = `dlnet update --yes`)")  # fmt: skip
    ap.add_argument("--keep", action="store_true", help="keep the containers")
    ap.add_argument("--report-dir", type=Path, help="default: qa/reports/<version>")
    ap.add_argument("--dry-run", action="store_true", help="list the rows and limits; no podman")
    ap.add_argument("--results-json", type=Path, help="also write the rows as JSON (qa/results.py)")
    args = ap.parse_args(argv)

    try:
        chosen = select_scenarios(args.select)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    th = load_thresholds()
    version = args.version or rsc.project_version()
    report_dir = args.report_dir or ROOT / "qa" / "reports" / version
    date = datetime.date.today().isoformat()
    env: dict[str, str] = {}
    results: list[Outcome] = []

    if args.dry_run:
        for sc in chosen:
            params, limits = split_limits(th[sc.id])
            print(f"{sc.id} {'[long] ' if sc.long else ''}{sc.title}")
            print(f"    parameters: {params_json(params)}")
            print(f"    limits: {params_json(limits)}")
        results = [Outcome(s, "NOT RUN", "DRY RUN") for s in chosen]
    else:
        if not shutil.which("podman"):
            print("error: podman is not installed", file=sys.stderr)
            return 2
        tmp = Path(tempfile.mkdtemp(prefix="dlnet-stress-dl-", dir=rm.mount_tmp()))
        try:
            pkgs: dict[str, Path] = {}
            if args.rpm:
                pkgs["rpm"] = args.rpm
            elif args.version:
                pkgs = rm.download_assets(args.version, tmp)
            if "rpm" not in pkgs or not pkgs["rpm"].is_file():
                print("error: give --rpm PATH or --version X.Y.Z", file=sys.stderr)
                return 2
            ctx = {"duration": args.duration, "memory": args.memory, "keep": args.keep,
                   "version": version, "update_via": args.update_via}  # fmt: skip
            art_dir = report_dir / "stress-artifacts"
            for sc in chosen:
                if sc.long and not args.long:
                    results.append(Outcome(sc, "SKIPPED", "long row: pass --long to run it"))
                    continue
                if sc.soak and not args.soak:
                    results.append(
                        Outcome(sc, "SKIPPED", "soak row (hours): pass --soak to run it")
                    )
                    continue
                if sc.gpu and not args.gpu:
                    results.append(
                        Outcome(sc, "SKIPPED", "needs a GPU in the container: pass --gpu")
                    )
                    continue
                print(f"[{sc.id}] {sc.title}", flush=True)
                chain: list[Path] = []
                if sc.id == "S7":
                    chain, why = fetch_chain(version, pkgs["rpm"], tmp)
                    if why:
                        results.append(Outcome(sc, "FAIL", why, {}, why, why))
                        print(f"  {sc.id} -> FAIL {why}", flush=True)
                        continue
                r = run_row(sc, th[sc.id], ctx, pkgs, chain, art_dir)
                print(f"  {sc.id} -> {r.status} {r.reason[:160]}", flush=True)
                results.append(r)
            env["image"] = IMAGE
            env["rpm"] = pkgs["rpm"].name
        except (RuntimeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / "stress.md"
    out.write_text(render_report(results, env, version, args.target, date, th), encoding="utf-8")
    logs = report_dir / "stress-logs"
    for r in results:
        if r.status == "FAIL" and r.log:
            logs.mkdir(exist_ok=True)
            (logs / f"{r.scenario.id}.log").write_text(r.log, encoding="utf-8")
    if args.results_json:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(
            json.dumps({"rows": [to_row(r) for r in results]}, indent=1) + "\n", encoding="utf-8"
        )
    print(f"report: {out}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


def to_row(o: Outcome) -> dict:
    """An Outcome as a `results.json` row; the measured values travel along as `metrics`."""
    return {
        "id": o.scenario.id, "state": o.status, "stage": "stress",
        "seconds": o.seconds, "reason": o.reason.replace("\n", " ")[:300], "metrics": o.metrics,
    }  # fmt: skip


def versions_of(rpms: list[Path], fallback: str) -> list[str]:
    """The release number of each rpm of the chain, from DLNet-X.Y.Z-linux-x64.rpm names."""
    out = []
    for p in rpms:
        m = re.search(r"DLNet-(\d+\.\d+\.\d+)-", p.name)
        out.append(m.group(1) if m else fallback)
    return out


def fetch_chain(version: str, new_rpm: Path, tmp: Path) -> tuple[list[Path], str]:
    """The rpms N-2, N-1, N of the update chain (downloaded for the old ones), or why not."""
    try:
        n2, n1 = chain_versions(version, RELEASES_DIR)
    except ValueError as e:
        return [], str(e)
    chain: list[Path] = []
    for i, v in enumerate((n2, n1)):
        dest = tmp / f"chain-{i}"
        dest.mkdir(exist_ok=True)
        got = rm.download_assets(v, dest)
        if "rpm" not in got:
            return [], f"release {v} has no rpm asset"
        chain.append(got["rpm"])
    # `podman cp` reads the path on the host, which may not see the cache of a sandboxed session;
    # the folder of the run is one it sees
    here = tmp / "chain-2" / new_rpm.name
    here.parent.mkdir(exist_ok=True)
    shutil.copy2(new_rpm, here)
    return [*chain, here], ""


if __name__ == "__main__":
    sys.exit(main())
