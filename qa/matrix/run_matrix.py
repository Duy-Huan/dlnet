"""Run the QA matrix (qa/matrix/matrix.json) on a REAL install of DLNet.

    python qa/matrix/run_matrix.py --version 2.5.0 --target container
    python qa/matrix/run_matrix.py --rpm dist/DLNet-2.6.0-linux-x64.rpm --target toolbox --jobs 3
    python qa/matrix/run_matrix.py --version 2.5.0 --upgrade-from 2.4.0 --target container
    python qa/matrix/run_matrix.py --version 2.5.0 --group CLI,MCP --select PW-001,PW-002

Targets (the package and every temp directory are removed afterwards, also after a failure):
  container  a throwaway Fedora container (`podman run`), the release rpm installed with dnf.
  toolbox    the Toolbx container `ai-agents` through `podman exec ... bash -lc`; each scenario gets
             a throwaway HOME / workspace under /tmp, the user's real ~/.config and workspace are
             never touched, and the rpm is removed at the end.

Scenarios marked `isolated` (install / update / uninstall of a channel) run in their own fresh
container of the scenario's image; the toolbox skips them (stated in the report).

`--upgrade-from X` installs release X first, lets it create a workspace (design + trial), updates
to the version under test (`--update-via dnf|dlnet`) and then runs the matrix: the update path on
every new release. Standard library only. Exit code 1 when a selected scenario FAILs.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import re
import shlex
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "qa"))
import run_scenarios as rs

MATRIX_JSON = HERE / "matrix.json"
SUPPORT_DIR = HERE / "support"
SUPPORT_IN = "/tmp/dlnet-qa-support"
PKG_IN = "/qa/pkg"
RELEASES = "https://github.com/Duy-Huan/DLNet/releases/download"
IMAGES = {
    "fedora": "registry.fedoraproject.org/fedora:latest",
    "debian": "docker.io/library/debian:12-slim",
    "node": "docker.io/library/node:22-slim",
}
SKIP = 77
NOT_RUN_RC = 78  # a step says "this cannot run here" (the agent journey without a signed-in AI CLI)
EXPECT = re.compile(
    r"^(exit \d+|stdout (not )?contains: .*|stdout matches: .*|file \S+ (contains: .*|absent|exists))$"
)


@dataclass
class Outcome:
    scenario: dict
    status: str  # PASS | FAIL | SKIPPED | NOT RUN | PENDING | UNEXPECTED PASS
    reason: str = ""
    tail: str = ""
    log: str = ""


# ------------------------------------------------------------------ expected lines


def check_line_is_known(line: str) -> None:
    if line.strip() and not line.strip().startswith("#") and not EXPECT.match(line.strip()):
        raise ValueError(f"unknown expect line: {line!r}")


def check_line(line: str, rc: int, out: str, read_file) -> tuple[bool, str]:
    """One Expected line: the old runner's lines plus `stdout matches: REGEX`."""
    m = re.fullmatch(r"stdout matches: (.*)", line.strip())
    if m:
        ok = re.search(m.group(1), out) is not None
        return ok, "" if ok else f"output does not match /{m.group(1)}/"
    return rs.check_expect(line, rc, out, read_file)


# ------------------------------------------------------------------ selection


def load_matrix() -> dict:
    import json

    return json.loads(MATRIX_JSON.read_text(encoding="utf-8"))


def select_scenarios(
    scs: list[dict], target: str, group: str | None, ids: list[str] | None
) -> list[dict]:
    """The scenarios this target runs. Pairwise rows belong to the environment they name."""
    if ids:
        unknown = set(ids) - {s["id"] for s in scs}
        if unknown:
            raise ValueError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
    out = []
    groups = {g.strip().upper() for g in group.split(",")} if group else None
    for s in scs:
        if s["group"] == "PW" and s["axes"].get("environment") != target:
            continue
        if ids and s["id"] not in ids:
            continue
        if groups and s["group"] not in groups:
            continue
        out.append(s)
    return out


# ------------------------------------------------------------------ targets


def mount_tmp() -> str:
    """A directory podman can bind-mount (the sandbox's default tmp is not visible to it)."""
    return "/tmp"


def podman(args: list[str], timeout: int = 900) -> tuple[int, str]:
    return rs.sh(["podman", *args], timeout)


class Target:
    name = ""
    sudo = ""
    nonroot = False

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def exec(self, script: str, timeout: int) -> tuple[int, str]:
        raise NotImplementedError

    def upload(self, src: Path, dest: str) -> None:
        raise NotImplementedError

    def download(self, src: str, dest: Path) -> None:
        raise NotImplementedError

    def start(self, pkgs: dict[str, Path], install_rpm: bool = True) -> None: ...

    def stop(self) -> None: ...


class ContainerTarget(Target):
    name = "container"

    def __init__(
        self, image: str = IMAGES["fedora"], keep: bool = False, run_args: tuple | list = ()
    ) -> None:
        super().__init__()
        self.image, self.keep, self.run_args = image, keep, list(run_args)
        self.cname = f"dlnet-qm-{int(time.time() * 1000) % 10**9}"

    def start(self, pkgs, install_rpm=True):
        mounts = []
        if pkgs:
            self.pkgdir = Path(tempfile.mkdtemp(prefix="dlnet-qm-pkg-", dir=mount_tmp()))
            for p in pkgs.values():
                shutil.copy2(p, self.pkgdir / p.name)
            mounts = ["-v", f"{self.pkgdir}:{PKG_IN}:ro,Z"]
        rc, out = podman(
            [
                "run",
                "-d",
                "--name",
                self.cname,
                *self.run_args,
                *mounts,
                self.image,
                "sleep",
                "infinity",
            ]
        )
        if rc:
            raise RuntimeError(f"cannot start the container: {out}")
        rpm = pkgs.get("rpm")
        if rpm and install_rpm:
            rc, out = self.exec(f"dnf install -y {PKG_IN}/{rpm.name}", 900)
            if rc:
                raise RuntimeError(f"rpm install failed: {out[-1500:]}")

    def exec(self, script, timeout):
        return rs.sh(["podman", "exec", self.cname, "bash", "-lc", script], timeout)

    def upload(self, src, dest):
        rc, out = podman(["cp", str(src), f"{self.cname}:{dest}"], 300)
        if rc:
            raise RuntimeError(f"cannot copy {src}: {out}")

    def download(self, src, dest):
        podman(["cp", f"{self.cname}:{src}", str(dest)], 300)

    def stop(self):
        if self.keep:
            print(f"kept container {self.cname}")
        else:
            podman(["rm", "-f", self.cname], 120)
        d = getattr(self, "pkgdir", None)
        if d:
            shutil.rmtree(d, ignore_errors=True)


class ToolboxTarget(Target):
    name = "toolbox"
    sudo = "sudo -n"
    nonroot = True

    def __init__(self, container: str = "ai-agents") -> None:
        super().__init__()
        self.container, self.rpm_in, self.installed = container, "/tmp/dlnet-qa.rpm", False

    def start(self, pkgs, install_rpm=True):
        rpm = pkgs.get("rpm")
        if rpm and install_rpm:
            rc, out = podman(["cp", str(rpm), f"{self.container}:{self.rpm_in}"], 300)
            if rc:
                raise RuntimeError(f"cannot copy the rpm: {out}")
            self.installed = True  # set first so stop() removes a half-done install
            rc, out = self.exec(f"{self.sudo} dnf install -y {self.rpm_in}", 900)
            if rc:
                raise RuntimeError(f"rpm install failed: {out[-1500:]}")

    def exec(self, script, timeout):
        return rs.sh(["podman", "exec", self.container, "bash", "-lc", script], timeout)

    def upload(self, src, dest):
        rc, out = podman(["cp", str(src), f"{self.container}:{dest}"], 300)
        if rc:
            raise RuntimeError(f"cannot copy {src}: {out}")

    def download(self, src, dest):
        podman(["cp", f"{self.container}:{src}", str(dest)], 300)

    def stop(self):
        if self.installed:
            self.exec(f"{self.sudo} dnf remove -y dlnet; rm -f {self.rpm_in}", 300)
        self.exec(f"rm -rf {SUPPORT_IN} /tmp/dlnet-qa.* /tmp/dlnet-qm-art", 120)


# ------------------------------------------------------------------ running


def prelude(t: Target, scratch: str, real_home: str, extra: dict[str, str]) -> str:
    env = {
        "SCRATCH": scratch, "REAL_HOME": real_home, "SUPPORT": SUPPORT_IN, "SUDO": t.sudo,
        "QA_TARGET": t.name, "QA_NONROOT": "1" if t.nonroot else "", "PKG_DIR": PKG_IN,
        "QA_ART": f"/tmp/dlnet-qm-art/{Path(scratch).name}", **extra,
    }  # fmt: skip
    lines = [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    lines += [
        # the toolbox exports XDG_* and CODEX_HOME that point into the REAL home: drop them,
        # otherwise the product honours them and writes there
        "unset XDG_CONFIG_HOME XDG_CACHE_HOME XDG_STATE_HOME XDG_DATA_HOME CODEX_HOME APPDATA",
        'export HOME="$SCRATCH/home" DLNET_WORKSPACE="$SCRATCH/ws"',
        'mkdir -p "$HOME" "$DLNET_WORKSPACE" "$QA_ART"; cd "$SCRATCH"',
    ]
    return "\n".join(lines) + "\n"


def probe_need(t: Target, need: str, cache: dict, ctx: dict) -> str:
    """'' when the need is met, else the reason it is not (cached)."""
    with t.lock:
        if need in cache:
            return cache[need]
        why = ""
        if need == "network":
            rc, _ = t.exec("timeout 8 bash -c '</dev/tcp/github.com/443'", 30)
            why = "" if rc == 0 else "no network from the target (github.com:443)"
        elif need == "browser":
            rc, _ = t.exec(
                "test -x /usr/lib64/chromium-browser/headless_shell || command -v chromium-browser >/dev/null || command -v chromium >/dev/null",
                30,
            )
            if rc:
                rc, out = t.exec(
                    f"{t.sudo} dnf install -y --setopt=install_weak_deps=False chromium-headless",
                    2400,
                )
                why = "" if rc == 0 else f"chromium cannot be installed: {out[-200:].strip()}"
        elif need == "browser-drive":
            # python3 + a venv with Playwright (it drives the system Chromium; no browser download)
            rc, out = t.exec(
                f"test -x /opt/qa-pw/bin/python && test -x /usr/lib64/chromium-browser/headless_shell || "
                f"({t.sudo} dnf install -y --setopt=install_weak_deps=False chromium-headless python3 "
                f"libatomic >/dev/null 2>&1 && {t.sudo} python3 -m venv /opt/qa-pw && "
                f"{t.sudo} /opt/qa-pw/bin/pip install -q playwright)",
                2400,
            )
            why = "" if rc == 0 else f"playwright cannot be installed: {out[-200:].strip()}"
        elif need in (
            "tool:git",
            "tool:python3",
        ):  # the clean image may lack it (the rpm only recommends git)
            tool = need[5:]
            rc, out = t.exec(
                f"command -v {tool} >/dev/null || {t.sudo} dnf install -y -q {tool} >/dev/null", 900
            )
            why = "" if rc == 0 else f"{tool} cannot be installed: {out[-200:].strip()}"
        elif need == "tool:pytest":  # the system Python's: the installed program has none
            rc, out = t.exec(
                f"python3 -m pytest --version >/dev/null 2>&1 || "
                f"{t.sudo} dnf install -y -q python3-pytest >/dev/null",
                900,
            )
            why = "" if rc == 0 else f"pytest cannot be installed: {out[-200:].strip()}"
        elif need == "upgrade":
            why = "" if ctx.get("upgrade_from") else "run with --upgrade-from X"
        elif need.startswith("pkg:"):
            ch = need[4:]
            names = {"rpm": "rpm", "deb": "deb", "npm": "npm"}
            why = (
                ""
                if names.get(ch) in ctx["pkgs"]
                else f"no {ch} package (use --version X to download all assets)"
            )
        else:
            why = f"unknown need {need!r}"
        cache[need] = why
        return why


MISSING = re.compile(r"FEATURE MISSING:? ?(.*)")


def apply_pending(sc: dict, rc: int, out: str, problems: list[str]) -> Outcome | None:
    """A scenario for a feature that does not exist yet (`pending` in the generator).

    It runs for real and must fail *cleanly*: its script prints `... FEATURE MISSING: <what>`.
    That is PENDING (reported, not a failure). A crash without the marker is a FAIL, and a pass
    is UNEXPECTED PASS (the feature arrived: remove the mark). None when the scenario is not pending.
    """
    if not sc.get("pending"):
        return None
    if not problems and rc == 0:
        return Outcome(
            sc, "UNEXPECTED PASS",
            f"the feature exists now ({sc['pending']}): remove `pending` from the generator",
            rs.tail(out, 3), out,
        )  # fmt: skip
    m = MISSING.search(out)
    if m:
        return Outcome(
            sc,
            "PENDING",
            f"{sc['pending']}: {m.group(1).strip() or 'feature missing'}",
            rs.tail(out, 3),
            out,
        )
    return Outcome(
        sc, "FAIL",
        "pending scenario failed without the feature-missing marker: " + "; ".join(problems or [f"exit {rc}"]),
        rs.tail(out, 25), out,
    )  # fmt: skip


def apply_not_run(sc: dict, rc: int, out: str) -> Outcome | None:
    """Exit 78 of a scenario step is NOT RUN (never a failure): the precondition is the user's to meet."""
    if rc != NOT_RUN_RC:
        return None
    return Outcome(
        sc, "NOT RUN", rs.tail(out, 2).replace("\n", " ") or "precondition missing", log=out
    )


def split_serial(scs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(parallel, serial): scenarios that use fixed ports (8780 / 8781) run one at a time, after the rest."""
    return [s for s in scs if not s.get("serial")], [s for s in scs if s.get("serial")]


def plan_upgrade(
    old: str | None, new: str | None, new_rpm: Path | None, old_rpm: Path | None
) -> tuple[str | None, str | None]:
    """Validate an upgrade run and return (old version, new version).

    The old package is a release asset (`--upgrade-from X`) or a local file (`--upgrade-from-rpm`);
    the new one is `--version Y` (release asset) or `--rpm` (a build, named DLNet-Y-linux-x64.rpm).
    """

    def of(path: Path | None) -> str | None:
        m = re.search(r"DLNet-(\d+\.\d+\.\d+)-linux-x64\.rpm$", path.name) if path else None
        return m.group(1) if m else None

    if old_rpm and not old:
        old = of(old_rpm)
    if not (new or new_rpm):
        raise ValueError("an upgrade run needs --version or --rpm for the version under test")
    if not new and new_rpm:
        new = of(new_rpm)
        if not new:
            raise ValueError(
                f"cannot read a version from {new_rpm.name}: name it DLNet-X.Y.Z-linux-x64.rpm"
            )
    if old and new:
        a, b = (tuple(int(x) for x in v.split(".")) for v in (old, new))
        if a == b:
            raise ValueError(f"upgrade from the same version {old}")
        if a > b:
            raise ValueError(f"upgrade from {old} to the older {new}")
    return old, new


def run_scenario(sc: dict, t: Target, ctx: dict, cache: dict, art_dir: Path) -> Outcome:
    if sc["tier"] == "human":
        return Outcome(sc, "NOT RUN", "human tier: " + sc["reason"])
    if sc["tier"] == "agent" and not ctx.get("agent"):
        return Outcome(sc, "NOT RUN", "agent tier: pass --agent (needs logged-in CLIs)")
    for need in sc["needs"]:
        why = probe_need(t, need, cache, ctx)
        if why:
            return Outcome(sc, "SKIPPED", why)
    if sc["isolated"] and t.name != "container":
        return Outcome(
            sc,
            "SKIPPED",
            "isolated install scenarios run in fresh containers only (use --target container)",
        )
    host = t
    fresh: ContainerTarget | None = None
    if sc["isolated"]:
        fresh = ContainerTarget(IMAGES.get(sc["image"] or "fedora", IMAGES["fedora"]))
        host = fresh
    try:
        if fresh:
            fresh.start(ctx["pkgs"], install_rpm=False)
            fresh.upload(SUPPORT_DIR, SUPPORT_IN)
            fresh.upload(HERE / "inventory.json", f"{SUPPORT_IN}/inventory.json")
        rc, out = host.exec("mktemp -d /tmp/dlnet-qa.XXXXXX", 60)
        scratch = out.strip().splitlines()[-1] if rc == 0 and out.strip() else ""
        if not scratch.startswith("/tmp/dlnet-qa."):
            return Outcome(sc, "FAIL", "cannot create the scratch directory", rs.tail(out))
        pre = prelude(host, scratch, ctx["real_home"], ctx["env"])
        try:
            t0 = time.time()
            rc, out = host.exec(pre + sc["steps"], sc["timeout"])
            not_run = apply_not_run(sc, rc, out)
            if not_run:
                return not_run
            if rc == SKIP:
                return Outcome(
                    sc,
                    "SKIPPED",
                    "precondition missing (step exit 77): " + rs.tail(out, 2).replace("\n", " "),
                    log=out,
                )

            def read_file(path: str) -> str | None:
                r, text = host.exec(pre + f'cat "{path}" 2>/dev/null', 60)
                return text if r == 0 else None

            problems = [
                m
                for line in sc["expect"]
                for ok, m in [check_line(line, rc, out, read_file)]
                if not ok
            ]
            host.exec(f"test -d /tmp/dlnet-qm-art/{Path(scratch).name}", 30)
            pend = apply_pending(sc, rc, out, problems)
            if pend:
                return pend
            if not problems and "ROW SKIP" in out:
                why = re.search(r"ROW SKIP (.*)", out)
                return Outcome(sc, "SKIPPED", why.group(1) if why else "row skipped", log=out)
            if not problems:
                return Outcome(sc, "PASS", f"{time.time() - t0:.0f}s", rs.tail(out, 3), out)
            return Outcome(sc, "FAIL", "; ".join(problems), rs.tail(out, 25), out)
        finally:
            _collect(host, f"/tmp/dlnet-qm-art/{Path(scratch).name}", art_dir / sc["id"])
            if sc["cleanup"]:
                host.exec(pre + sc["cleanup"], 300)
            host.exec(f"rm -rf {shlex.quote(scratch)} /tmp/dlnet-qm-art/{Path(scratch).name}", 60)
    finally:
        if fresh:
            fresh.stop()


def _collect(t: Target, src: str, dest: Path) -> None:
    rc, out = t.exec(f"ls {src} 2>/dev/null | head -1", 30)
    if rc == 0 and out.strip():
        dest.mkdir(parents=True, exist_ok=True)
        t.download(src + "/.", dest)


# ------------------------------------------------------------------ packages


def download_assets(version: str, dest: Path) -> dict[str, Path]:
    """The linux-x64 release assets of a version: rpm, deb and the npm launcher."""
    names = {
        "rpm": f"DLNet-{version}-linux-x64.rpm", "deb": f"DLNet-{version}-linux-x64.deb",
        "npm": f"winxkin-dlnet-{version}.tgz",
    }  # fmt: skip
    got: dict[str, Path] = {}
    for key, name in names.items():
        out = dest / name
        try:
            urllib.request.urlretrieve(f"{RELEASES}/v{version}/{name}", out)
            got[key] = out
        except OSError as e:
            print(f"  asset {name}: {e}", flush=True)
    return got


def project_version() -> str:
    return rs.project_version()


# ------------------------------------------------------------------ upgrade path


def prepare_upgrade(t: Target, ctx: dict, old: Path, new_rpm: Path, via: str) -> None:
    """Install the old release, let it write a workspace, update to the version under test."""
    t.exec(f"{t.sudo} dnf remove -y dlnet", 300)
    t.upload(old, "/tmp/dlnet-old.rpm")
    rc, out = t.exec(f"{t.sudo} dnf install -y /tmp/dlnet-old.rpm", 900)
    if rc:
        raise RuntimeError(f"cannot install the old release: {out[-800:]}")
    ws = "/tmp/dlnet-qm-upgrade-ws"
    rc, out = t.exec(
        f"rm -rf {ws}; mkdir -p {ws}; export DLNET_WORKSPACE={ws} HOME={ws}/home; mkdir -p $HOME; "
        f"dlnet run-script {SUPPORT_IN}/upgrade_probe.py prepare {ws}",
        900,
    )
    ctx["upgrade_prepare"] = out
    if rc:
        raise RuntimeError(f"the old release could not create its workspace: {out[-800:]}")
    if via == "dlnet":
        rc, out = t.exec(f"{t.sudo} dlnet update --yes", 900)
    else:
        t.upload(new_rpm, "/tmp/dlnet-new.rpm")
        rc, out = t.exec(f"{t.sudo} dnf install -y /tmp/dlnet-new.rpm", 900)
    ctx["upgrade_update"] = out
    if rc:
        raise RuntimeError(f"update to the version under test failed: {out[-800:]}")
    ctx["env"]["UPG_WS"] = ws
    ctx["env"]["UPG_FROM"] = ctx["upgrade_from"]


# ------------------------------------------------------------------ report


def render_report(
    results: list[Outcome], env: dict[str, str], version: str, target: str, date: str
) -> str:
    counts = {
        s: sum(r.status == s for r in results)
        for s in ("PASS", "FAIL", "SKIPPED", "NOT RUN", "PENDING", "UNEXPECTED PASS")
    }
    lines = [
        f"# QA matrix run - DLNet {version} on {target}", "", f"Date: {date}  ",
        *[f"{k}: {v}  " for k, v in env.items()], "",
        "Totals: " + ", ".join(f"{v} {k}" for k, v in counts.items()), "",
        "Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).", "",
        "| ID | Group | Tier | Result | Detail |", "|---|---|---|---|---|",
    ]  # fmt: skip
    for r in results:
        d = r.reason.replace("|", "/").replace("\n", " ")[:220]
        lines.append(
            f"| {r.scenario['id']} | {r.scenario['group']} | {r.scenario['tier']} | {r.status} | {d} |"
        )
    lines += ["", "## Not automated (human tier or not run)", ""]
    for r in results:
        if r.status == "NOT RUN":
            lines.append(f"- {r.scenario['id']}: {r.scenario['title']} ({r.reason})")
            if r.scenario.get("human_steps"):
                lines.append(f"  - steps: {r.scenario['human_steps'].replace(chr(10), ' ')}")
    pend = [r for r in results if r.status in ("PENDING", "UNEXPECTED PASS")]
    if pend:
        lines += ["", "## Pending features", "",
                  ("These scenarios exist for features not built yet. PENDING is expected; "
                  "UNEXPECTED PASS means the feature is there and the mark must go."), ""]  # fmt: skip
        lines += [f"- {r.status} {r.scenario['id']}: {r.reason}" for r in pend]
    for r in results:
        if r.status == "FAIL":
            lines += ["", f"## FAIL {r.scenario['id']}: {r.scenario['title']}", "", f"Reason: {r.reason}", "",
                      "```", r.tail, "```"]  # fmt: skip
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rpm", type=Path, help="local rpm to install (replaces the downloaded one)")
    ap.add_argument(
        "--version",
        help="download this release's linux-x64 packages (rpm, deb) from GitHub",
    )
    ap.add_argument(
        "--upgrade-from", help="install this release first, create data, update, then run"
    )
    ap.add_argument(
        "--upgrade-from-rpm", type=Path, help="local rpm of the old release (offline upgrade run)"
    )
    ap.add_argument("--update-via", choices=["dnf", "dlnet"], default="dnf")
    ap.add_argument("--target", choices=["container", "toolbox"], default="container")
    ap.add_argument("--group", help="comma-separated groups, e.g. CLI,MCP,PW")
    ap.add_argument("--select", help="comma-separated scenario ids")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--report-dir", type=Path, help="default: qa/reports/<version>")
    ap.add_argument("--dry-run", action="store_true", help="select and report only; no podman")
    args = ap.parse_args(argv)

    try:
        chosen = select_scenarios(load_matrix()["scenarios"], args.target, args.group,
                                  [i.strip() for i in args.select.split(",")] if args.select else None)  # fmt: skip
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not chosen:
        print("error: no scenario selected", file=sys.stderr)
        return 2
    new_version = args.version
    if args.upgrade_from or args.upgrade_from_rpm:
        try:
            old_version, new_version = plan_upgrade(
                args.upgrade_from, args.version, args.rpm, args.upgrade_from_rpm
            )
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        args.upgrade_from = old_version or "local"
    version = new_version or project_version()
    report_dir = args.report_dir or ROOT / "qa" / "reports" / version
    date = datetime.date.today().isoformat()
    env: dict[str, str] = {}
    results: list[Outcome] = []
    art_dir = report_dir / f"artifacts-{args.target}"

    if args.dry_run:
        results = [Outcome(s, "NOT RUN", "dry run") for s in chosen]
    else:
        if not shutil.which("podman"):
            print("error: podman is not installed", file=sys.stderr)
            return 2
        tmp = Path(tempfile.mkdtemp(prefix="dlnet-qm-dl-", dir=mount_tmp()))
        t: Target = (
            ContainerTarget(keep=args.keep) if args.target == "container" else ToolboxTarget()
        )
        try:
            pkgs = download_assets(args.version, tmp) if args.version else {}
            if args.rpm:
                pkgs["rpm"] = args.rpm
            if "rpm" not in pkgs or not pkgs["rpm"].is_file():
                print("error: give --rpm PATH or --version X.Y.Z", file=sys.stderr)
                return 2
            ctx: dict = {
                "pkgs": pkgs,
                "agent": args.agent,
                "env": {},
                "upgrade_from": args.upgrade_from,
            }
            t.start(pkgs, install_rpm=not args.upgrade_from)
            t.upload(SUPPORT_DIR, SUPPORT_IN)
            t.upload(HERE / "inventory.json", f"{SUPPORT_IN}/inventory.json")
            if args.upgrade_from:
                (tmp / "old").mkdir()
                if args.upgrade_from_rpm:
                    old_rpm = args.upgrade_from_rpm
                else:
                    old = download_assets(args.upgrade_from, tmp / "old")
                    if "rpm" not in old:
                        raise RuntimeError(f"release {args.upgrade_from} has no rpm asset")
                    old_rpm = old["rpm"]
                prepare_upgrade(t, ctx, old_rpm, pkgs["rpm"], args.update_via)
            _, rh = t.exec('printf %s "$HOME"', 60)
            ctx["real_home"] = rh.strip()
            cache: dict[str, str] = {}
            lock = threading.Lock()

            def one(sc: dict) -> Outcome:
                with lock:
                    print(f"[{sc['id']}] {sc['title']}", flush=True)
                r = run_scenario(sc, t, ctx, cache, art_dir)
                with lock:
                    print(f"  {sc['id']} -> {r.status} {r.reason[:160]}", flush=True)
                return r

            par, ser = split_serial(chosen)
            with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                results = list(pool.map(one, par))
            results += [one(sc) for sc in ser]  # fixed ports: alone, after the parallel pool
            for k, cmd in {"Fedora": "cat /etc/fedora-release || cat /etc/os-release | head -2",
                           "dlnet": "dlnet --version"}.items():  # fmt: skip
                env[k] = (t.exec(cmd, 60)[1].strip().splitlines() or ["?"])[0]
            if args.upgrade_from:
                env["upgraded from"] = f"{args.upgrade_from} via {args.update_via}"
        except (RuntimeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        finally:
            t.stop()
            shutil.rmtree(tmp, ignore_errors=True)

    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / f"matrix-{date}-{args.target}.md"
    out.write_text(render_report(results, env, version, args.target, date), encoding="utf-8")
    logs = report_dir / f"matrix-{date}-{args.target}-logs"
    for r in results:
        if r.status == "FAIL" and r.log:
            logs.mkdir(exist_ok=True)
            (logs / f"{r.scenario['id']}.log").write_text(r.log, encoding="utf-8")
    print(f"report: {out}")
    return 1 if any(r.status in ("FAIL", "UNEXPECTED PASS") for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
