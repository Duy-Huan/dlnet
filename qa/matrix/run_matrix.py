"""Run the QA matrix (qa/matrix/matrix.json) on a REAL install of DLNet.

    python qa/matrix/run_matrix.py --version 2.5.0 --target container
    python qa/matrix/run_matrix.py --rpm dist/DLNet-2.6.0-linux-x64.rpm --target toolbox --jobs 3
    python qa/matrix/run_matrix.py --version 2.5.0 --upgrade-from 2.4.0 --target container
    python qa/matrix/run_matrix.py --version 2.5.0 --group CLI,MCP --select PW-001,PW-002

Targets (the package and every temp directory are removed afterwards, also after a failure):
  container  a throwaway Fedora container (`podman run`), the release rpm installed with dnf.
  toolbox    the Toolbx container `ai-agents` through `podman exec ... bash -lc`; each scenario gets
             a throwaway HOME / workspace under /tmp, the user's real ~/.config and workspace are
             never touched, and the rpm is removed at the end. REFUSES to start when DLNet is
             already installed there (it would remove the owner's program): use `installed`.
  installed  the DLNet that is ALREADY in the Toolbx container (`--container`, default
             `ai-agents`). Never installs, removes, downgrades or reinstalls a package; every row
             has its own HOME, workspace, registry, config folders and free ports under /tmp;
             rows that must install or remove something (LC-*, UPG-*, J7) and rows that need the
             default ports (J11) run in fresh containers instead. A before/after check of the
             owner's files and package version fails the run on any difference
             (`qa/guard.py`).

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
import getpass
import json
import os
import random
import re
import shlex
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "qa"))
import guard
import results as qres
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
    seconds: float = 0.0
    metrics: dict = field(default_factory=dict)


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
    scs: list[dict],
    target: str,
    group: str | None,
    ids: list[str] | None,
    sample: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """The scenarios this target runs. Pairwise rows belong to the environment they name; the
    installed product takes both environments (it is a real non-root user's machine).

    `sample` keeps that many pairwise (PW) rows, chosen with `random.Random(seed)`: the same seed
    gives the same rows, and the seed goes into the report."""
    if ids:
        unknown = set(ids) - {s["id"] for s in scs}
        if unknown:
            raise ValueError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
    out = []
    groups = {g.strip().upper() for g in group.split(",")} if group else None
    for s in scs:
        if s["group"] == "PW" and target != "installed" and s["axes"].get("environment") != target:
            continue
        if ids and s["id"] not in ids:
            continue
        if groups and s["group"] not in groups:
            continue
        out.append(s)
    if sample is not None:
        pw = [s for s in out if s["group"] == "PW"]
        keep = {s["id"] for s in random.Random(seed).sample(pw, min(sample, len(pw)))}
        out = [s for s in out if s["group"] != "PW" or s["id"] in keep]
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
    support_in = SUPPORT_IN  # where the probes are uploaded inside the target
    guarded = False  # True: scripts are audited and a shell guard is put in front (`installed`)

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def audit(self, body: str) -> None:
        """Refuse a script before it is sent (only the installed target does)."""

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
        rc, out = self.exec("rpm -q dlnet --qf '%{VERSION}' 2>/dev/null || command -v dlnet", 60)
        if rc == 0 and out.strip():
            raise RuntimeError(
                f"DLNet is already installed in {self.container} ({out.strip().splitlines()[-1]}): "
                "the toolbox target installs a package and removes it at the end, which would "
                "uninstall the owner's own program. Use --target installed to test what is there."
            )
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


class InstalledTarget(Target):
    """The DLNet that is already installed in a container (the owner's Toolbx). It never installs,
    removes, downgrades or reinstalls a package, never uses sudo, never kills by pattern, and every
    script it sends is audited first (`guard.audit_script`) and runs behind shell guards."""

    name = "installed"
    sudo = ""
    nonroot = True
    guarded = True
    BODY = "\n#QA-BODY\n"  # in front: the runner's own prelude (trusted); after: audited

    def __init__(
        self,
        container: str = "ai-agents",
        run_id: str | None = None,
        account: guard.Account | None = None,
    ) -> None:
        super().__init__()
        self.container = container
        self.account = account
        self.nonroot = account.non_root if account is not None else True
        self.run_id = run_id or f"{os.getpid()}-{int(time.time())}"
        self.base = f"/tmp/dlnet-qa-run-{self.run_id}"
        self.support_in = f"{self.base}/support"

    def audit(self, body: str) -> None:
        guard.check_script(body)

    def exec(self, script, timeout):
        if self.BODY in script:
            _head, body = script.split(self.BODY, 1)
            guard.check_script(body)
        else:
            guard.check_script(script)
        return rs.sh(guard.exec_argv(self.container, self.account, script), timeout)

    def start(self, pkgs, install_rpm=True):
        rc, out = rs.sh(guard.exec_argv(self.container, self.account, "command -v dlnet"), 60)
        if rc:
            raise RuntimeError(
                f"DLNet is not installed in {self.container}: nothing to test (this target never "
                f"installs). Output: {out.strip()[-200:]}"
            )
        rc, out = self.exec(f"mkdir -p {self.base}", 60)
        if rc:
            raise RuntimeError(f"cannot create the scratch folder {self.base}: {out[-200:]}")

    def upload(self, src, dest):
        """`podman cp` makes root-owned files. A folder the user made holds them, flat and without
        caches, so the user can delete every one of them again."""
        if not dest.startswith("/tmp/dlnet-qa"):
            raise RuntimeError(f"refusing to copy outside the scratch folder: {dest}")
        src = Path(src)
        staging = Path(tempfile.mkdtemp(prefix="dlnet-qa-upload.", dir=mount_tmp()))
        try:
            if src.is_dir():
                self.exec(f"mkdir -p {dest}", 60)
                for f in src.iterdir():
                    if f.is_file():
                        shutil.copy2(f, staging / f.name)
                rc, out = podman(["cp", f"{staging}/.", f"{self.container}:{dest}"], 300)
            else:
                rc, out = podman(["cp", str(src), f"{self.container}:{dest}"], 300)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        if rc:
            raise RuntimeError(f"cannot copy {src}: {out}")

    def download(self, src, dest):
        podman(["cp", f"{self.container}:{src}", str(dest)], 300)

    def stop(self):
        # only what this run created, by exact name
        self.exec(f"rm -rf {self.base}; rmdir /tmp/dlnet-qm-art 2>/dev/null; true", 120)


# ------------------------------------------------------------------ running


def login_dirs(t: Target) -> dict[str, str]:
    """The folders the owner's LOGIN shell names for the Claude and Codex logins (CLAUDE_CONFIG_DIR,
    CODEX_HOME), under names of our own: the guarded prelude drops CLAUDE*/CODEX*. Only read later."""
    _, out = t.exec('printf "%s\\n%s" "${CLAUDE_CONFIG_DIR:-}" "${CODEX_HOME:-}"', 60)
    parts = (out.strip("\n").split("\n") + ["", ""])[:2]
    names = ("QA_CLAUDE_DIR", "QA_CODEX_DIR")
    return {k: v.strip() for k, v in zip(names, parts) if v.strip()}


def prelude(t: Target, scratch: str, real_home: str, extra: dict[str, str]) -> str:
    env = {
        "SCRATCH": scratch, "REAL_HOME": real_home, "SUPPORT": getattr(t, "support_in", SUPPORT_IN), "SUDO": t.sudo,
        "QA_TARGET": t.name, "QA_NONROOT": "1" if t.nonroot else "", "PKG_DIR": PKG_IN,
        "QA_ART": f"/tmp/dlnet-qm-art/{Path(scratch).name}", **extra,
    }  # fmt: skip
    lines = [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    lines += [
        # the toolbox exports XDG_*, CODEX_HOME and CLAUDE_CONFIG_DIR of the REAL home: drop them,
        # otherwise the product honours them and writes there
        "unset CLAUDE_CONFIG_DIR XDG_CONFIG_HOME XDG_CACHE_HOME XDG_STATE_HOME XDG_DATA_HOME",
        "unset CODEX_HOME APPDATA",
        'export HOME="$SCRATCH/home" DLNET_WORKSPACE="$SCRATCH/ws"',
        'mkdir -p "$HOME" "$DLNET_WORKSPACE" "$QA_ART"; cd "$SCRATCH"',
    ]
    if getattr(t, "guarded", False):
        # the owner's own settings must not leak in or out: every DLNet, MLflow, GitHub, AI-agent
        # and XDG variable is dropped, the agent config folders and the byte-code cache go to the
        # scratch folder, and the commands that change packages or kill by pattern are refused
        lines += [
            (
                "for v in $(compgen -e); do case $v in DLNET_*|MLFLOW_*|GH_*|GITHUB_*|CLAUDE*|CODEX*|"
                "ANTHROPIC_*|OPENAI_*|GEMINI_*|HF_*|WANDB_*|XDG_*) unset $v;; esac; done"
            ),
            'export DLNET_WORKSPACE="$SCRATCH/ws" CLAUDE_CONFIG_DIR="$HOME/.claude"',
            'export CODEX_HOME="$HOME/.codex" PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_CACHE_DIR="$SCRATCH/torchinductor"',
            guard.SHELL_GUARDS,
        ]
        return "\n".join(lines) + InstalledTarget.BODY
    return "\n".join(lines) + "\n"


def probe_need(t: Target, need: str, cache: dict, ctx: dict) -> str:
    """'' when the need is met, else the reason it is not (cached)."""
    with t.lock:
        if need in cache:
            return cache[need]
        why = ""
        if getattr(t, "guarded", False) and need != "network":
            why = look_for(t, need, ctx)
        elif need == "network":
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


LOOK = {  # what the installed target checks for instead of installing it
    "tool:git": "command -v git", "tool:python3": "command -v python3",
    "tool:pytest": "python3 -m pytest --version",
    "browser": "command -v chromium-browser || command -v chromium || test -x /usr/lib64/chromium-browser/headless_shell",
    "browser-drive": "test -x /opt/qa-pw/bin/python && command -v chromium-browser",
}  # fmt: skip


def look_for(t: Target, need: str, ctx: dict) -> str:
    """The installed product: a missing tool is a SKIP with the reason, never an install."""
    if need in LOOK:
        rc, _ = t.exec(LOOK[need] + " >/dev/null 2>&1", 60)
        return (
            ""
            if rc == 0
            else f"{need} is not in the installed environment (the QA never installs a package there)"
        )
    if need.startswith("pkg:"):
        have = need[4:] in ctx["pkgs"]
        return (
            ""
            if have
            else f"no {need[4:]} package given (--rpm / --version), needed by rows that run in a fresh container"
        )
    if need == "upgrade":
        return "an update path run needs a fresh container (--target container --upgrade-from X)"
    return f"unknown need {need!r}"


def detect_absent(t: Target, sup: str) -> set[str]:
    """Inventory keys and scenario prefixes the INSTALLED version does not have (it may be older
    than the QA tools): `cli:<cmd>`, `ui:form:<cmd>`, `mcp:tool:<name>`. Empty when unknown."""
    rc, out = t.exec(f'dlnet run-script "{sup}/capabilities.py"', 300)
    m = re.search(r"CAPABILITIES (\{.*\})", out)
    if rc or not m:
        return set()
    have = json.loads(m.group(1))
    inv = json.loads((HERE / "inventory.json").read_text(encoding="utf-8"))
    absent: set[str] = set()
    for key in inv:
        parts = key.split(":")
        if parts[0] == "cli" and parts[1] not in ("dlnet",) and parts[1] not in have["commands"]:
            absent.add(f"cli:{parts[1]}")
        elif parts[0] == "ui" and parts[1] == "form" and parts[2] not in have["commands"]:
            absent.add(f"ui:form:{parts[2]}")
        elif key.startswith("mcp:tool:") and parts[2] not in have["tools"]:
            absent.add(key)
    return absent


def is_absent(key: str, absent: set[str]) -> bool:
    return any(key == a or key.startswith(a + ":") for a in absent)


def filtered_inventory(absent: set[str], dest: Path) -> Path:
    inv = json.loads((HERE / "inventory.json").read_text(encoding="utf-8"))
    dest.write_text(
        json.dumps({k: v for k, v in inv.items() if not is_absent(k, absent)}), encoding="utf-8"
    )
    return dest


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


# A row that talks to the network (an update, a download, a package install) and fails is only a
# product failure when the network was there. The probe is plain bash, outside DLNet.
NET_ROW = re.compile(
    r"dlnet update|api\.github|github\.com|releases/download|npm (view|install)|dnf install -y /|--update-via"
)
NET_HOSTS = ("api.github.com", "github.com")
FEDORA_MIRROR = "mirrors.fedoraproject.org"


def net_probe(host: Target, hosts: tuple[str, ...]) -> list[str]:
    """The hosts that are NOT reachable on 443 from where the row ran, right now."""
    down = []
    for h in hosts:
        rc, _ = host.exec(f"timeout 8 bash -c '</dev/tcp/{h}/443'", 30)
        if rc != 0:
            down.append(h)
    return down


def env_check(host: Target, sc: dict, out: Outcome) -> Outcome:
    """FAIL -> BLOCKED when the row needs the network and a probe outside DLNet shows it is gone."""
    if out.status != "FAIL" or not (
        "network" in sc["needs"] or NET_ROW.search(sc["steps"]) or sc["isolated"]
    ):
        return out
    hosts = NET_HOSTS + ((FEDORA_MIRROR,) if sc["isolated"] else ())
    down = net_probe(host, hosts)
    if not down:
        return out
    out.status = "BLOCKED"
    out.reason = (
        f"environment: {', '.join(down)}:443 not reachable (probe outside DLNet, "
        f"{datetime.datetime.now(datetime.timezone.utc):%H:%M:%SZ}); the row failed with: {out.reason}"
    )
    return out


def run_scenario(sc: dict, t: Target, ctx: dict, cache: dict, art_dir: Path) -> Outcome:
    t0 = time.time()
    out = _run_scenario(sc, t, ctx, cache, art_dir)
    out.seconds = round(time.time() - t0, 1)
    return out


def _run_scenario(sc: dict, t: Target, ctx: dict, cache: dict, art_dir: Path) -> Outcome:
    if sc["tier"] == "human":
        return Outcome(sc, "NOT RUN", "human tier: " + sc["reason"])
    if sc["tier"] == "agent" and not ctx.get("agent"):
        return Outcome(sc, "NOT RUN", "agent tier: pass --agent (needs logged-in CLIs)")
    if ctx.get("absent"):
        gone = [
            c
            for c in sc["covers"]
            if c.startswith(("cli:", "ui:form:", "mcp:tool:")) and is_absent(c, ctx["absent"])
        ]
        if gone:
            return Outcome(
                sc, "SKIPPED",
                f"not in the installed version (the QA tools are newer): {', '.join(sorted({g.split(':')[1] if g.startswith('cli:') else g for g in gone}))}",
            )  # fmt: skip
    for need in sc["needs"]:
        why = probe_need(t, need, cache, ctx)
        if why:
            return Outcome(sc, "SKIPPED", why)
    if sc["isolated"] and t.name == "toolbox":
        return Outcome(
            sc,
            "SKIPPED",
            "isolated install scenarios run in fresh containers only (use --target container)",
        )
    # on the installed product, rows that install or remove something and rows that need the
    # default ports (the owner may have a dashboard there) go to a fresh container by themselves
    isolate = sc["isolated"] or (getattr(t, "guarded", False) and sc.get("serial"))
    if isolate and not ctx["pkgs"].get("rpm"):
        return Outcome(
            sc, "SKIPPED",
            "runs in a fresh container, which needs the release package: give --rpm or --version",
        )  # fmt: skip
    host = t
    fresh: ContainerTarget | None = None
    if isolate:
        fresh = ContainerTarget(IMAGES.get(sc["image"] or "fedora", IMAGES["fedora"]))
        host = fresh
    try:
        if fresh:
            fresh.start(ctx["pkgs"], install_rpm=not sc["isolated"])
            fresh.upload(SUPPORT_DIR, SUPPORT_IN)
            fresh.upload(
                ctx.get("inventory", HERE / "inventory.json"), f"{SUPPORT_IN}/inventory.json"
            )
        try:
            getattr(host, "audit", lambda body: None)(sc["steps"] + "\n" + sc["cleanup"])
        except guard.GuardViolation as e:
            return Outcome(
                sc, "SKIPPED",
                f"would change the machine, which the installed target never does: {e}",
            )  # fmt: skip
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
            return env_check(
                host, sc, Outcome(sc, "FAIL", "; ".join(problems), rs.tail(out, 25), out)
            )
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
        for s in ("PASS", "FAIL", "BLOCKED", "SKIPPED", "NOT RUN", "PENDING", "UNEXPECTED PASS")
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


# ------------------------------------------------------------------ rows, before / after


def to_row(o: Outcome, stage: str) -> dict:
    """An Outcome as a `results.json` row (PENDING = SKIPPED with the reason, a surprise = FAIL)."""
    state = {"PENDING": qres.SKIPPED, "UNEXPECTED PASS": qres.FAIL}.get(o.status, o.status)
    reason = ("pending feature: " if o.status == "PENDING" else "") + o.reason
    return asdict(
        qres.Row(
            o.scenario["id"], state, o.seconds, reason.replace("\n", " ")[:300], stage, o.metrics
        )
    )


def take_snapshot(t: Target) -> dict[str, str]:
    rc, out = t.exec(guard.snapshot_script(), 300)
    if rc not in (0, 1):  # find exits 1 on a vanished file: that is a difference, not an error
        raise RuntimeError(f"cannot take the before/after snapshot (exit {rc}): {out[-300:]}")
    return guard.parse_snapshot(out)


def installed_version(t: Target) -> str:
    rc, out = t.exec("rpm -q dlnet --qf '%{VERSION}' 2>/dev/null", 60)
    return out.strip().splitlines()[-1] if rc == 0 and out.strip() else ""


def snapshot_outcome(
    before: dict, after: dict, ignore: tuple[str, ...], watched: tuple[str, ...] = ()
) -> Outcome:
    """The run's own check that it left the owner's machine as it found it."""
    sc = {"id": "GUARD-owner-files", "group": "GUARD", "tier": "automated",
          "title": "the owner's package and files are unchanged after the run"}  # fmt: skip
    diffs, other = guard.compare_split(before, after, ignore, watched)
    metrics = guard.other_metrics(other) if other else {}
    note = f"; {len(other)} changed by other programs (listed, not counted)" if other else ""
    if not diffs:
        return Outcome(
            sc,
            "PASS",
            f"{len(before)} entries unchanged (rpm {before.get('#rpm', '?')}){note}",
            metrics=metrics,
        )
    shown = "; ".join(diffs[:8]) + (f"; ... {len(diffs) - 8} more" if len(diffs) > 8 else "")
    return Outcome(
        sc,
        "FAIL",
        f"the run changed the owner's machine: {shown}{note}",
        shown,
        "\n".join(diffs),
        metrics=metrics,
    )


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
    ap.add_argument("--target", choices=["container", "toolbox", "installed"], default="container")
    ap.add_argument(
        "--container", default="ai-agents", help="installed / toolbox target: the container name"
    )
    ap.add_argument("--user", help="installed target: the container user to run as (default: you)")
    ap.add_argument("--sample", type=int, help="run only N pairwise (PW) rows, chosen with --seed")
    ap.add_argument("--seed", type=int, default=0, help="seed of --sample (printed in the report)")
    ap.add_argument(
        "--ignore", action="append", default=[],
        help="installed target: a path under the owner's HOME that changes by itself (repeatable; listed in the report)",
    )  # fmt: skip
    ap.add_argument("--results-json", type=Path, help="also write the rows as JSON (qa/results.py)")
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
                                  [i.strip() for i in args.select.split(",")] if args.select else None,
                                  args.sample, args.seed)  # fmt: skip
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
        account = None
        if args.target == "installed":
            try:
                account = guard.resolve_account(
                    lambda cmd, timeout=600: rs.sh(cmd, timeout),
                    args.container, args.user, getpass.getuser(),
                )  # fmt: skip
            except guard.AccountError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        tmp = Path(tempfile.mkdtemp(prefix="dlnet-qm-dl-", dir=mount_tmp()))
        t: Target = (
            ContainerTarget(keep=args.keep)
            if args.target == "container"
            else InstalledTarget(args.container, account=account)
            if args.target == "installed"
            else ToolboxTarget(args.container)
        )
        try:
            pkgs = download_assets(args.version, tmp) if args.version else {}
            if args.rpm:
                pkgs["rpm"] = args.rpm
            if args.target != "installed" and ("rpm" not in pkgs or not pkgs["rpm"].is_file()):
                print("error: give --rpm PATH or --version X.Y.Z", file=sys.stderr)
                return 2
            ctx: dict = {
                "pkgs": pkgs,
                "agent": args.agent,
                "env": {},
                "upgrade_from": args.upgrade_from,
            }
            t.start(pkgs, install_rpm=not args.upgrade_from)
            sup = getattr(t, "support_in", SUPPORT_IN)
            t.upload(SUPPORT_DIR, sup)
            inv_path = HERE / "inventory.json"
            if getattr(t, "guarded", False):
                ctx["absent"] = detect_absent(t, sup)
                inv_path = filtered_inventory(ctx["absent"], tmp / "inventory.json")
                ctx["inventory"] = inv_path
                if ctx["absent"]:
                    env["not in the installed version"] = ", ".join(sorted(ctx["absent"]))
            t.upload(inv_path, f"{sup}/inventory.json")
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
            if getattr(t, "guarded", False):
                ctx["env"].update(login_dirs(t))
                before = take_snapshot(t)
                if args.target == "installed" and not (args.version or args.rpm):
                    version = installed_version(t) or version
                    report_dir = args.report_dir or ROOT / "qa" / "reports" / version
                    art_dir = report_dir / f"artifacts-{args.target}"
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
            for i, r in enumerate(results):  # BLOCKED rows get one more try at the end of the run
                if r.status == "BLOCKED":
                    print(
                        f"[{r.scenario['id']}] run again: it was blocked by the environment",
                        flush=True,
                    )
                    again = one(r.scenario)
                    if again.status == "BLOCKED":
                        again.reason = "still blocked at the end of the run: " + again.reason
                    results[i] = again
            if getattr(t, "guarded", False):
                results.append(
                    snapshot_outcome(
                        before,
                        take_snapshot(t),
                        tuple(args.ignore),
                        tuple(
                            guard.home_relative(
                                [
                                    v
                                    for k, v in ctx["env"].items()
                                    if k.startswith("QA_") and k.endswith("_DIR")
                                ],
                                ctx["real_home"],
                            )
                        ),
                    )
                )
                env["ignored paths"] = ", ".join(args.ignore) or "none"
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
    if args.sample is not None:
        env["PW sample"] = f"{args.sample} rows, seed {args.seed}"
    out.write_text(render_report(results, env, version, args.target, date), encoding="utf-8")
    if args.results_json:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(
            json.dumps({"rows": [to_row(r, "matrix") for r in results]}, indent=1) + "\n",
            encoding="utf-8",
        )
    logs = report_dir / f"matrix-{date}-{args.target}-logs"
    for r in results:
        if r.status == "FAIL" and r.log:
            logs.mkdir(exist_ok=True)
            (logs / f"{r.scenario['id']}.log").write_text(r.log, encoding="utf-8")
    print(f"report: {out}")
    return 1 if any(r.status in ("FAIL", "UNEXPECTED PASS") for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
