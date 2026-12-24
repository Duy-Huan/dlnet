"""Run the install and agent-integration scenarios of qa/scenarios/ on a real RPM install.

    python qa/run_scenarios.py --rpm dist/DLNet-2.4.0-linux-x64.rpm --target container
    python qa/run_scenarios.py --version 2.4.0 --target toolbox --group INST
    python qa/run_scenarios.py --dry-run --select INST-001,MCP-001      # parse + report only
    python qa/run_scenarios.py --rpm X.rpm --agent                      # also the agent tier

Targets (always cleaned up, even after a failure):
  container  a throwaway `podman run` of registry.fedoraproject.org/fedora:latest, rpm mounted.
  toolbox    `podman exec ai-agents bash -lc` (plain `toolbox run` fails in the sandbox); every
             scenario gets a throwaway HOME / CODEX_HOME under /tmp, the real HOME is never written.

A scenario is one markdown file (format: qa/scenarios/README.md). Its Steps run in one bash
script inside the target with SCRATCH, HOME, CODEX_HOME, DLNET_WORKSPACE, REAL_HOME and SUDO set;
Expected lines are matched against the exit code, the output and files; Cleanup always runs.
Exit code 1 when any selected scenario FAILs. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "qa" / "scenarios"
IMAGE = "registry.fedoraproject.org/fedora:latest"
TOOLBOX = "ai-agents"
RELEASES = "https://github.com/Duy-Huan/DLNet/releases/download"
SKIP_CODE = 77  # a step may `exit 77` to say "precondition missing, skip me"
NOT_LOGGED_IN = re.compile(r"not logged in|please (run )?/?login|unauthenticated", re.IGNORECASE)
PROBES = {  # `feature:X` needs: a command that exits 0 when the installed dlnet has X
    "feature:update": "dlnet update --help >/dev/null 2>&1",
    "feature:mcp-stdio": "dlnet mcp --help 2>&1 | grep -q -- --stdio",
    "feature:mcp-register": "dlnet mcp --help 2>&1 | grep -q register",
}


@dataclass
class Scenario:
    id: str
    title: str
    automated: str = "yes"  # yes | agent | human
    needs: list[str] = field(default_factory=list)
    timeout: int = 300
    steps: str = ""
    expect: list[str] = field(default_factory=list)
    cleanup: str = ""
    path: Path | None = None


@dataclass
class Result:
    scenario: Scenario
    status: str  # PASS | FAIL | SKIPPED | NOT RUN
    reason: str = ""
    tail: str = ""


# ---------------------------------------------------------------- parsing (no PyYAML)


def parse_front_matter(text: str) -> tuple[dict[str, object], str]:
    """Split `---` front matter (flat `key: value`, `[a, b]` lists) from the body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("missing front matter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise ValueError("unterminated front matter") from None
    meta: dict[str, object] = {}
    for line in lines[1:end]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"bad front matter line: {line!r}")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value.strip("\"'")
    return meta, "\n".join(lines[end + 1 :])


def sections(body: str) -> dict[str, list[tuple[str, str]]]:
    """`## Heading` -> [(fence language, fenced text), ...] (prose is ignored)."""
    out: dict[str, list[tuple[str, str]]] = {}
    current, fence, buf = "", None, []
    for line in body.splitlines():
        if fence is None and line.startswith("## "):
            current = line[3:].strip().lower()
            out.setdefault(current, [])
        elif fence is None and line.startswith("```"):
            fence, buf = line[3:].strip(), []
        elif fence is not None and line.startswith("```"):
            out.setdefault(current, []).append((fence, "\n".join(buf)))
            fence = None
        elif fence is not None:
            buf.append(line)
    if fence is not None:
        raise ValueError("unterminated code fence")
    return out


def parse_scenario(text: str, path: Path | None = None) -> Scenario:
    meta, body = parse_front_matter(text)
    for key in ("id", "title", "automated"):
        if key not in meta:
            raise ValueError(f"front matter lacks {key!r}")
    if meta["automated"] not in ("yes", "agent", "human"):
        raise ValueError(f"automated must be yes|agent|human, not {meta['automated']!r}")
    sec = sections(body)
    needs = meta.get("needs", [])
    if not isinstance(needs, list):
        raise ValueError("needs must be a [list]")  # noqa: TRY004
    return Scenario(
        id=str(meta["id"]),
        title=str(meta["title"]),
        automated=str(meta["automated"]),
        needs=needs,
        timeout=int(str(meta.get("timeout", "300"))),
        steps="\n".join(t for lang, t in sec.get("steps", []) if lang in ("sh", "bash")),
        expect="\n".join(t for lang, t in sec.get("expected", []) if lang == "expect").splitlines(),
        cleanup="\n".join(t for lang, t in sec.get("cleanup", []) if lang in ("sh", "bash")),
        path=path,
    )


def load_scenarios(directory: Path = SCENARIOS) -> list[Scenario]:
    found = [
        parse_scenario(p.read_text(encoding="utf-8"), p)
        for p in sorted(directory.glob("*.md"))
        if p.name != "README.md"
    ]
    ids = [s.id for s in found]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ids")
    return found


def select(
    scenarios: list[Scenario], ids: str | None = None, group: str | None = None
) -> list[Scenario]:
    if ids:
        want = [i.strip() for i in ids.split(",") if i.strip()]
        unknown = set(want) - {s.id for s in scenarios}
        if unknown:
            raise ValueError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
        scenarios = [s for s in scenarios if s.id in want]
    if group:
        scenarios = [s for s in scenarios if s.id.split("-")[0] == group.upper()]
    return scenarios


# ---------------------------------------------------------------- expected lines


def check_expect(line: str, rc: int, out: str, read_file) -> tuple[bool, str]:
    """Match one Expected line. `read_file(path)` returns the file text or None if absent."""
    line = line.strip()
    if not line or line.startswith("#"):
        return True, ""
    m = re.fullmatch(r"exit (\d+)", line)
    if m:
        ok = rc == int(m.group(1))
        return ok, "" if ok else f"exit {rc}, expected {m.group(1)}"
    m = re.fullmatch(r"stdout (not )?contains: (.*)", line)
    if m:
        found = m.group(2) in out
        ok = found != bool(m.group(1))
        return ok, "" if ok else f"output {'has' if found else 'lacks'} {m.group(2)!r}"
    m = re.fullmatch(r"file (\S+) contains: (.*)", line)
    if m:
        text = read_file(m.group(1))
        ok = text is not None and m.group(2) in text
        return (
            ok,
            ""
            if ok
            else f"{m.group(1)} {'lacks' if text is not None else 'is absent:'} {m.group(2)!r}",
        )
    m = re.fullmatch(r"file (\S+) (absent|exists)", line)
    if m:
        present = read_file(m.group(1)) is not None
        ok = present == (m.group(2) == "exists")
        return ok, "" if ok else f"{m.group(1)} is {'present' if present else 'absent'}"
    return False, f"unknown expect line: {line!r}"


# ---------------------------------------------------------------- targets


def sh(cmd: list[str], timeout: int = 600, inp: str | None = None) -> tuple[int, str]:
    try:
        r = subprocess.run(
            cmd, input=inp, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as e:
        return 127, f"command not found: {e.filename}"
    except subprocess.TimeoutExpired as e:
        partial = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else e.stdout
        return 124, (partial or "") + f"\n[timeout after {timeout}s]"
    return r.returncode, (r.stdout or "") + (r.stderr or "")


class Target:
    """Where scenarios run: `exec(script)` -> (rc, output)."""

    name = ""
    sudo = ""

    def start(self, rpm: Path | None) -> None: ...

    def exec(self, script: str, timeout: int) -> tuple[int, str]:
        raise NotImplementedError

    def stop(self) -> None: ...


class ContainerTarget(Target):
    name = "container"

    def __init__(self, image: str = IMAGE, keep: bool = False):
        self.image, self.keep = image, keep
        self.cname = f"dlnet-qa-{int(time.time())}"

    def start(self, rpm):
        mounts = ["-v", f"{rpm.resolve()}:/qa/dlnet.rpm:ro,Z"] if rpm else []
        rc, out = sh(
            ["podman", "run", "-d", "--name", self.cname, *mounts, self.image, "sleep", "infinity"]
        )
        if rc:
            raise RuntimeError(f"cannot start the container: {out}")
        if rpm:
            rc, out = sh(["podman", "exec", self.cname, "dnf", "install", "-y", "/qa/dlnet.rpm"])
            if rc:
                raise RuntimeError(f"rpm install failed: {out[-1500:]}")

    def exec(self, script, timeout):
        return sh(["podman", "exec", self.cname, "bash", "-lc", script], timeout)

    def stop(self):
        if self.keep:
            print(f"kept container {self.cname}")
        else:
            sh(["podman", "rm", "-f", self.cname], 120)


class ToolboxTarget(Target):
    name = "toolbox"
    sudo = "sudo -n"

    def __init__(self, container: str = TOOLBOX):
        self.container = container
        self.rpm_in = "/tmp/dlnet-qa.rpm"
        self.installed = False

    def start(self, rpm):
        if rpm:
            rc, out = sh(["podman", "cp", str(rpm), f"{self.container}:{self.rpm_in}"])
            if rc:
                raise RuntimeError(f"cannot copy the rpm: {out}")
            self.installed = True  # set first so stop() removes a half-done install
            rc, out = self.exec(f"{self.sudo} dnf install -y {self.rpm_in}", 900)
            if rc:
                raise RuntimeError(f"rpm install failed: {out[-1500:]}")

    def exec(self, script, timeout):
        return sh(["podman", "exec", self.container, "bash", "-lc", script], timeout)

    def stop(self):
        if self.installed:
            self.exec(f"{self.sudo} dnf remove -y dlnet; rm -f {self.rpm_in}", 300)


# ---------------------------------------------------------------- running


def prelude(sudo: str, scratch: str, real_home: str) -> str:
    return (
        f"export SCRATCH={shlex.quote(scratch)} REAL_HOME={shlex.quote(real_home)} "
        f"SUDO={shlex.quote(sudo)}\n"
        'export HOME="$SCRATCH/home" CODEX_HOME="$SCRATCH/home/.codex" '
        'DLNET_WORKSPACE="$SCRATCH/ws"\n'
        "unset CLAUDE_CONFIG_DIR\n"  # else `dlnet mcp register claude` writes the owner's file
        'mkdir -p "$HOME" "$CODEX_HOME" "$DLNET_WORKSPACE"\ncd "$SCRATCH"\n'
    )


def tail(text: str, n: int = 15) -> str:
    return "\n".join(text.rstrip().splitlines()[-n:])


def run_one(sc: Scenario, target: Target, real_home: str, agent: bool, probes: dict) -> Result:
    if sc.automated == "human":
        return Result(sc, "NOT RUN", "human tier: follow the steps by hand")
    if sc.automated == "agent" and not agent:
        return Result(sc, "NOT RUN", "agent tier: pass --agent (needs logged-in CLIs)")
    for need in sc.needs:
        if need not in probes:
            if need.startswith("cli:"):
                cmd = f"command -v {shlex.quote(need[4:])} >/dev/null"
            elif need in PROBES:
                cmd = PROBES[need]
            elif need == "rpm":
                cmd = "command -v dlnet >/dev/null"
            else:
                return Result(sc, "FAIL", f"unknown need {need!r}")
            probes[need] = target.exec(cmd, 60)[0] == 0
        if not probes[need]:
            return Result(sc, "SKIPPED", f"needs {need}")
    rc, out = target.exec("mktemp -d /tmp/dlnet-qa.XXXXXX", 60)
    scratch = out.strip().splitlines()[-1] if rc == 0 and out.strip() else ""
    if not scratch.startswith("/tmp/dlnet-qa."):
        return Result(sc, "FAIL", "cannot create the scratch directory", tail(out))
    pre = prelude(target.sudo, scratch, real_home)
    try:
        attempts = 2 if sc.automated == "agent" else 1
        for _ in range(attempts):
            rc, out = target.exec(pre + sc.steps, sc.timeout)
            if rc == SKIP_CODE:
                return Result(sc, "SKIPPED", "precondition missing (step exit 77)", tail(out))
            if sc.automated == "agent" and NOT_LOGGED_IN.search(out):
                return Result(sc, "SKIPPED", "CLI is not logged in", tail(out))

            def read_file(path: str) -> str | None:
                r, text = target.exec(pre + f'cat "{path}" 2>/dev/null', 60)
                return text if r == 0 else None

            problems = [
                msg
                for line in sc.expect
                for ok, msg in [check_expect(line, rc, out, read_file)]
                if not ok
            ]
            if not problems:
                return Result(sc, "PASS", tail=tail(out, 5))
        return Result(sc, "FAIL", "; ".join(problems), tail(out))
    finally:
        if sc.cleanup:
            target.exec(pre + sc.cleanup, 300)
        target.exec(f"rm -rf {shlex.quote(scratch)}", 60)


def download_rpm(version: str, dest: Path) -> Path:
    arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "x64"
    name = f"DLNet-{version}-linux-{arch}.rpm"
    out = dest / name
    urllib.request.urlretrieve(f"{RELEASES}/v{version}/{name}", out)
    return out


def project_version() -> str:
    m = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    return m.group(1) if m else "unknown"


def render_report(results: list[Result], env: dict[str, str], version: str, target: str) -> str:
    lines = [
        f"# Install and agent-integration scenarios - DLNet {version}",
        "",
        f"Date: {datetime.date.today().isoformat()}  ",
        f"Target: {target}  ",
    ]
    lines += [f"{k}: {v}  " for k, v in env.items()]
    lines += ["", "| ID | Title | Result | Detail |", "|---|---|---|---|"]
    for r in results:
        detail = r.reason.replace("|", "/").replace("\n", " ")
        title = r.scenario.title.replace("|", "/")
        lines.append(f"| {r.scenario.id} | {title} | {r.status} | {detail} |")
    counts = {
        s: sum(r.status == s for r in results) for s in ("PASS", "FAIL", "SKIPPED", "NOT RUN")
    }
    lines += ["", "Totals: " + ", ".join(f"{v} {k}" for k, v in counts.items()), ""]
    for r in results:
        if r.status == "FAIL" and r.tail:
            lines += [f"## {r.scenario.id} output (tail)", "", "```", r.tail, "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--rpm", type=Path, help="local DLNet rpm to install in the target")
    src.add_argument("--version", help="download this release's rpm from GitHub")
    ap.add_argument("--target", choices=["container", "toolbox"], default="container")
    ap.add_argument("--select", help="comma-separated scenario ids")
    ap.add_argument("--group", help="scenario group, e.g. INST")
    ap.add_argument("--agent", action="store_true", help="also run the agent tier")
    ap.add_argument("--keep", action="store_true", help="keep the container (container target)")
    ap.add_argument("--report-dir", type=Path, help="default: qa/reports/<version>")
    ap.add_argument("--dry-run", action="store_true", help="parse and report only; no podman")
    args = ap.parse_args(argv)

    try:
        chosen = select(load_scenarios(), args.select, args.group)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not chosen:
        print("error: no scenario selected", file=sys.stderr)
        return 2
    version = args.version or project_version()
    report_dir = args.report_dir or ROOT / "qa" / "reports" / version
    env: dict[str, str] = {}
    results: list[Result] = []

    if args.dry_run:
        results = [Result(s, "NOT RUN", "dry run") for s in chosen]
    else:
        if not shutil.which("podman"):
            print("error: podman is not installed", file=sys.stderr)
            return 2
        tmp = Path(tempfile.mkdtemp(prefix="dlnet-qa-rpm-"))
        target = ContainerTarget(keep=args.keep) if args.target == "container" else ToolboxTarget()
        try:
            rpm = args.rpm or (download_rpm(args.version, tmp) if args.version else None)
            if rpm is None or not rpm.is_file():
                print("error: give --rpm PATH or --version X.Y.Z", file=sys.stderr)
                return 2
            target.start(rpm)
            _, real_home = target.exec('printf %s "$HOME"', 60)
            probes: dict[str, bool] = {}
            for sc in chosen:
                print(f"[{sc.id}] {sc.title}", flush=True)
                results.append(run_one(sc, target, real_home.strip(), args.agent, probes))
                print(f"  -> {results[-1].status} {results[-1].reason}", flush=True)
            _, env["Fedora"] = target.exec("cat /etc/fedora-release", 60)
            for cli in ("dlnet", "claude", "codex", "agy"):
                _, v = target.exec(f"{cli} --version 2>&1 | head -1", 60)
                env[f"{cli} --version"] = v.strip() or "not installed"
        except (RuntimeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        finally:
            target.stop()
            shutil.rmtree(tmp, ignore_errors=True)

    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / f"install-{datetime.date.today().isoformat()}.md"
    out.write_text(render_report(results, env, version, args.target), encoding="utf-8")
    print(f"report: {out}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
