"""`dlnet doctor`: what works on this machine and what to fix, one implementation for the CLI, the
MCP tool `dlnet_doctor` and the dashboard first-run panel.

Every check returns `{"id", "name", "status" (ok | warn | fail), "detail", "fix"}`; `fix` is empty
only when the status is ok. A check reports a problem, it never raises. Checks that reach the
network (`ca_store` is local, `update` is not) can be skipped with `offline=True`.
"""

from __future__ import annotations

import contextlib
import shutil
import ssl
import sys
import urllib.error
from pathlib import Path

from . import __version__, ports

PORTS = {"dashboard": ports.DASHBOARD, "mcp": ports.MCP}  # `dlnet ui` and `dlnet serve` defaults
MIN_FREE_MB, WARN_FREE_MB = (
    200,
    2000,
)  # below the first a run cannot export; below the second it may not
CA_FIX = (
    "install the system CA certificates (Debian: ca-certificates, Fedora: ca-certificates) or point "
    "SSL_CERT_FILE at a PEM bundle"
)


def check(cid: str, name: str, status: str, detail: str, fix: str = "") -> dict:
    return {"id": cid, "name": name, "status": status, "detail": detail, "fix": fix}


def _torch_version() -> str | None:
    from . import envsetup

    return envsetup.torch_version()


def check_python() -> list[dict]:
    ok = sys.version_info >= (3, 10)
    return [check("python", "python", "ok" if ok else "fail", sys.version.split()[0],
                  "" if ok else "DLNet needs Python 3.10 or newer")]  # fmt: skip


def check_install() -> list[dict]:
    from . import selfmanage

    inst = selfmanage.detect_install()
    if inst.kind == "unknown":
        return [check("install", "install", "warn", "DLNet could not tell how it was installed",
                      "update and uninstall with the tool you installed it with (pip, pipx, uv, ...)")]  # fmt: skip
    return [check("install", "install", "ok", f"{inst.kind} ({inst.prefix})")]


def check_torch() -> list[dict]:
    tv = _torch_version()
    return [check("torch", "torch", "ok" if tv else "fail", tv or "not installed",
                  "" if tv else "pip install torch (or `dlnet env setup` for the GPU build)")]  # fmt: skip


def check_device() -> list[dict]:
    from . import envsetup

    sc = envsetup.scan()
    has_gpu = sc["kind"] in ("cuda", "rocm")
    cuda_ok = False
    if _torch_version():
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001 - a check reports, it never crashes doctor
            cuda_ok = False
    if has_gpu and not cuda_ok and getattr(sys, "frozen", False):
        from . import gpuenv

        if gpuenv.state()["state"] == "ready":  # the program runs there: `gpu environment` says how
            return [check("device", "device", "ok", f"{sc['kind']} (commands run in the GPU environment, "
                          "see `gpu environment`)")]  # fmt: skip
        return [
            check("device", "device", "ok", f"{sc['kind']} (the bundled program runs on the CPU)")
        ]
    if has_gpu and not cuda_ok:
        return [check("device", "device", "warn", f"a {sc['kind']} GPU is present but torch cannot use it",
                      "run `dlnet env setup` to install the matching torch build")]  # fmt: skip
    return [check("device", "device", "ok", sc["kind"] + (" (GPU usable)" if cuda_ok else ""))]


def check_gpu_env() -> list[dict]:
    """The installed program's GPU environment (`dlnet env setup`, dlnet/gpuenv.py): no GPU; a GPU
    and no environment; the environment is ready; or it is for another version of DLNet."""
    from . import envsetup, gpuenv

    if not envsetup.installed_program():
        return []

    sc = envsetup.scan()
    if sc["kind"] not in ("cuda", "rocm"):
        return [
            check(
                "gpu_env", "gpu environment", "ok", "no GPU found: the bundled CPU program is used"
            )
        ]
    st = gpuenv.state()
    gpu = sc["gpus"][0]["name"]
    if st["state"] == "none":
        return [check("gpu_env", "gpu environment", "warn", f"a GPU ({gpu}) was found, but there is no GPU "
                      "environment: DLNet runs on the CPU",
                      "run `dlnet env setup` (about 6 GB of disk) to train on the GPU")]  # fmt: skip
    if st["state"] == "broken":
        return [check("gpu_env", "gpu environment", "warn", f"the GPU environment {st['dir']} cannot be used "
                      "(interpreter missing, or owned by another user or writable by everybody)",
                      "run `dlnet env setup` to make it again")]  # fmt: skip
    if st["state"] == "stale":
        return [check("gpu_env", "gpu environment", "warn", f"the GPU environment is for dlnet "
                      f"{st['marker'].get('dlnet')}, this is dlnet {__version__}: DLNet runs on the CPU",
                      "run `dlnet env setup` to update it")]  # fmt: skip
    probe = envsetup.probe_torch(python=st["python"])
    if not probe.get("available"):
        return [check("gpu_env", "gpu environment", "warn", f"the GPU environment has torch "
                      f"{probe.get('version')} but it cannot use the GPU ({probe.get('error') or 'not available'})",
                      "check the driver, then run `dlnet env setup`")]  # fmt: skip
    return [check("gpu_env", "gpu environment", "ok", f"ready: torch {probe['version']} on "
                  f"{', '.join(probe.get('devices') or [])} ({st['dir']})")]  # fmt: skip


def _workspace() -> Path:
    from .cli_util import workspace_default

    return Path(workspace_default()).expanduser()


def check_workspace() -> list[dict]:
    ws = _workspace()
    try:
        ws.mkdir(parents=True, exist_ok=True)
        probe = ws / ".dlnet_doctor"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        return [check("workspace", "output folder", "fail", f"{ws}: {e}",
                      "pick a writable folder: set DLNET_WORKSPACE or use --out")]  # fmt: skip
    return [check("workspace", "output folder", "ok", f"{ws.resolve()} is writable")]


def check_disk() -> list[dict]:
    ws = _workspace()
    probe = ws
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_mb = shutil.disk_usage(probe).free // 1024**2
    except OSError as e:  # pragma: no cover - an unreadable mount point
        return [check("disk", "disk space", "warn", f"cannot read the free space of {probe}: {e}",
                      "check the disk of the workspace folder")]  # fmt: skip
    detail = f"{free_mb:,} MB free where {ws} lives"
    if free_mb < MIN_FREE_MB:
        return [
            check(
                "disk", "disk space", "fail", detail, "free some disk space or move DLNET_WORKSPACE"
            )
        ]
    if free_mb < WARN_FREE_MB:
        return [check("disk", "disk space", "warn", detail,
                      "a design run writes several packages: free space or move DLNET_WORKSPACE")]  # fmt: skip
    return [check("disk", "disk space", "ok", detail)]


def check_ports() -> list[dict]:
    """A port held by DLNet itself is running, not a problem; only another program is a warning."""
    running = [f"{name} port {port} (running)" for name, port in PORTS.items()
               if ports.in_use(port) and ports.held_by(port, "dlnet")]  # fmt: skip
    busy = [f"{name} port {port} ({ports.holder(port)})" for name, port in PORTS.items()
            if ports.in_use(port) and not ports.held_by(port, "dlnet")]  # fmt: skip
    free = [f"{n} {p}" for n, p in PORTS.items() if not ports.in_use(p)]
    if busy:
        detail = (
            "in use: " + ", ".join(busy) + (f"; running: {', '.join(running)}" if running else "")
        )
        return [check("ports", "ports", "warn", detail,
                      "stop that program, or start DLNet with another port (--port); DLNet never picks one itself")]  # fmt: skip
    if running:
        return [check("ports", "ports", "ok", ", ".join(running)
                      + (f"; free: {', '.join(free)}" if free else ""))]  # fmt: skip
    return [check("ports", "ports", "ok", ", ".join(free) + " are free")]


def check_leafgit() -> list[dict]:
    """LeafGit next to DLNet: installed or not, its port (8765) and whether it conflicts."""
    found = shutil.which("leafgit") or shutil.which("lgit")
    port = ports.LEAFGIT
    clash = sorted(n for n, p in PORTS.items() if p == port)
    if clash:
        return [check("leafgit", "leafgit", "warn", f"DLNet's {', '.join(clash)} port is {port}, LeafGit's port",
                      "start DLNet with another port (--port)")]  # fmt: skip
    where = f"installed ({found})" if found else "not installed (optional)"
    if not ports.in_use(port):
        return [check("leafgit", "leafgit", "ok", f"{where}; port {port} is free, DLNet uses "
                      f"{PORTS['dashboard']} and {PORTS['mcp']}: no conflict")]  # fmt: skip
    if ports.held_by(port, "leafgit"):
        return [check("leafgit", "leafgit", "ok", f"{where}; running on port {port}, DLNet uses "
                      f"{PORTS['dashboard']} and {PORTS['mcp']}: no conflict")]  # fmt: skip
    return [check("leafgit", "leafgit", "warn", f"{where}; port {port} is held by {ports.holder(port)}, "
                  "not LeafGit",
                  "stop that program or start LeafGit on another port")]  # fmt: skip


def check_ca_store() -> list[dict]:
    from . import netutil

    n = netutil.tls_context().cert_store_stats().get("x509_ca", 0)
    if not n:
        return [check("ca_store", "ca store", "fail",
                      "no trusted CA certificates: HTTPS (update, fetch) cannot verify any server", CA_FIX)]  # fmt: skip
    return [check("ca_store", "ca store", "ok", f"{n} trusted CA certificates")]


def check_update() -> list[dict]:
    from . import selfmanage

    kind = selfmanage.detect_install().kind
    try:
        rel = selfmanage.latest_release(kind)
    except (urllib.error.URLError, ssl.SSLError) as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, ssl.SSLError):
            return [check("update", "update", "fail", f"TLS verification failed: {reason}", CA_FIX)]
        return [check("update", "update", "warn", f"cannot reach the release server (offline?): {reason}",
                      "check the network or proxy; DLNet works offline, only `dlnet update` needs it")]  # fmt: skip
    except (OSError, selfmanage.SelfManageError) as e:
        return [check("update", "update", "warn", f"release lookup failed: {e}",
                      "try `dlnet update --check` again later")]  # fmt: skip
    return [check("update", "update", "ok", f"release server reachable; latest {rel['version']}")]


def check_colab() -> list[dict]:
    from . import colab

    cb = colab.binary()
    return [check("colab", "colab", "ok" if cb else "warn", cb or "not installed (optional)",
                  "" if cb else "pip install google-colab-cli (only for remote training)")]  # fmt: skip


def check_agents() -> list[dict]:
    out = []
    for tool in ("claude", "codex"):
        p = shutil.which(tool)
        out.append(check(f"agent_{tool}", tool, "ok" if p else "warn", p or "not on PATH (optional AI advisor)",
                         "" if p else f"install the {tool} CLI to use `--advisor {tool}`"))  # fmt: skip
    return out


def check_smoke() -> dict:
    import io
    import tempfile

    from . import cli
    from .cli_tools import make_synthetic_csv
    from .cli_util import EXIT_INTERRUPTED

    try:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):  # fmt: skip
            csv = make_synthetic_csv(Path(tmp) / "s.csv", rows=160)
            rc = cli.main(["design", "--data", str(csv), "--target", "y", "--budget", "5s",
                           "--topk", "1", "--per-family", "1", "--zoo", "2", "--evolve", "0",
                           "--out", str(Path(tmp) / "out")])  # fmt: skip
            if rc == EXIT_INTERRUPTED:  # Ctrl-C ends doctor too; it is not a failed check
                raise KeyboardInterrupt
            ok = rc == 0 and (Path(tmp) / "out" / "leaderboard.json").exists()
        return check("smoke", "smoke design", "ok" if ok else "fail", "a 5 second design run "
                     + ("finished" if ok else f"failed (exit {rc})"),
                     "" if ok else "run `dlnet quickstart` and read the error above")  # fmt: skip
    except SystemExit as e:
        return check("smoke", "smoke design", "fail", f"a 5 second design run stopped: {e}",
                     "run `dlnet quickstart` and read the error")  # fmt: skip
    except Exception as e:  # noqa: BLE001 - a check reports, it never crashes doctor
        return check("smoke", "smoke design", "fail", f"{type(e).__name__}: {e}",
                     "reinstall DLNet: https://github.com/Duy-Huan/dlnet/releases")  # fmt: skip


def run_checks(smoke: bool = False, offline: bool = False) -> list[dict]:
    """All checks in display order. `smoke` adds a 5 second design run; `offline` skips the
    release-server lookup."""
    groups = [check_python, check_install, check_torch, check_device, check_gpu_env, check_workspace,
              check_disk, check_ports, check_leafgit, check_ca_store]  # fmt: skip
    if not offline:
        groups.append(check_update)
    groups += [check_colab, check_agents]
    checks = [c for g in groups for c in g()]
    if smoke:
        checks.append(check_smoke())
    return checks


def report(checks: list[dict]) -> dict:
    """`{"ok", "version", "checks"}`: ok unless a check failed (a warning does not fail doctor)."""
    return {
        "ok": all(c["status"] != "fail" for c in checks),
        "version": __version__,
        "checks": checks,
    }
