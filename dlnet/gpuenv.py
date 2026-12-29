"""The GPU environment of the installed program (BUG-028): `dlnet env setup` in the rpm/deb/exe.

The installed program is a frozen bundle with the CPU build of torch and no pip, so it cannot install
the CUDA build next to itself. Instead `env setup` makes a real virtual environment,
`~/.dlnet/gpu` (DLNET_GPU_ENV), with a system Python 3.11 to 3.15, and puts into it

1. torch, the row of `envsetup.WHEEL_TABLE` that the driver can run,
2. DLNet itself, the SAME version as the running program (the wheel of its GitHub release;
   DLNET_WHEEL = a path or URL overrides it, for tests and offline machines) with the `design` extra
   and pytest,
3. a matrix product on the device,

and writes a marker (`dlnet-gpu.json`: dlnet version, torch, wheel tag, python). `dlnet/handover.py`
then runs every command in that environment. A failed step says which step it was, removes nothing
the user made, and the next `env setup` continues (steps done are in `dlnet-gpu.partial.json`) or,
when the interpreter of the environment is broken, rebuilds only the folder DLNet made.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path

from . import __version__, cli_util, envsetup

MARKER = "dlnet-gpu.json"
PARTIAL = "dlnet-gpu.partial.json"
PYTHONS = tuple(f"python3.{m}" for m in range(15, 10, -1))  # tried after `python3`
MIN_MINOR, MAX_MINOR = 11, 15
NEED_GB = {"gpu": 6.0, "cpu": 2.0}
WHEEL_ENV = "DLNET_WHEEL"
LAUNCHER_ENV = "DLNET_LAUNCHER"  # set by handover.py for the process it starts in the environment
STEPS = ("venv", "torch", "dlnet", "verify")


def env_dir() -> Path:
    """The environment folder (DLNET_GPU_ENV, else ~/.dlnet/gpu)."""
    given = os.environ.get("DLNET_GPU_ENV")
    return Path(given).expanduser() if given else Path.home() / ".dlnet" / "gpu"


def python_of(d: Path) -> Path:
    return d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def read_marker(d: Path | None = None) -> dict | None:
    """The marker as a dict; None when there is none or it cannot be read."""
    try:
        data = json.loads(((d or env_dir()) / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def trusted(path: Path) -> str | None:
    """Why `path` must not be used (another user owns it, or everybody can write it); None if fine.

    A symlink (the interpreter of a venv points at the system Python, owned by root) is judged by
    its own owner: its mode bits mean nothing. On Windows the folder of the user is the boundary."""
    if os.name == "nt":  # pragma: no cover - windows
        return None
    try:
        st = path.lstat()
    except OSError as e:
        return f"cannot be read ({e.strerror})"
    if st.st_uid != os.getuid():
        return "belongs to another user"
    if not stat.S_ISLNK(st.st_mode) and st.st_mode & stat.S_IWOTH:
        return "is writable by everybody"
    return None


def untrusted(d: Path) -> str | None:
    """`<path> <why>` of the first path that keeps handover.py from using the environment `d` (the paths
    it checks: the marker, the interpreter and its folder), else None."""
    vpy = python_of(d)
    found = ((p, trusted(p)) for p in (d / MARKER, vpy, vpy.parent) if p.exists())
    return next((f"{p} {why}" for p, why in found if why), None)


def _close(path: Path) -> None:
    """Take the write permission of everybody (a umask of 000) from something DLNet has just made."""
    with contextlib.suppress(OSError):
        path.chmod(stat.S_IMODE(path.stat().st_mode) & ~stat.S_IWOTH)


def launcher() -> str | None:
    """The installed program (rpm/deb/exe) that handed THIS process over to the GPU environment, or
    None when this is not such a process.

    A server that was handed over (`dlnet ui`, `serve`, `mcp`) lives in the environment, where DLNet
    looks like a pip install in a venv: `update`, `uninstall`, `doctor` and `env` must still act on
    and describe the installed program. The answer is trusted only when the process really runs in
    the GPU environment (`sys.prefix` is its folder), the marker there is the user's own and names
    the same program as `DLNET_LAUNCHER`: a variable from outside cannot redirect to another program."""
    given = os.environ.get(LAUNCHER_ENV)
    if not given or getattr(sys, "frozen", False):
        return None
    d = env_dir()
    try:
        inside = Path(sys.prefix).resolve() == d.resolve()
    except OSError:  # pragma: no cover - a path that cannot be resolved
        return None
    marker = read_marker(d)
    if not inside or marker is None or trusted(d / MARKER) or marker.get("launcher") != given:
        return None
    return given if Path(given).is_file() else None


# ----------------------------------------------------------------------------- the system Python


def _hint() -> str:
    return {
        "debian": "sudo apt install python3 python3-venv",
        "fedora": "sudo dnf install python3",
        "windows": "winget install Python.Python.3.12",
        "macos": "brew install python@3.12",
    }.get(cli_util.os_family(), "install Python 3.11 to 3.15 with your package manager")


def system_python() -> list[str]:
    """The command of a system Python 3.11 to 3.15 that has `venv` (`python3`, then `python3.15`
    down to `python3.11`; `py -3` on Windows). Raises EnvError naming the package to install."""
    cands = [["py", "-3"]] if os.name == "nt" else [[n] for n in ("python3", *PYTHONS)]
    seen_without_venv = None
    for cand in cands:
        exe = shutil.which(cand[0])
        if not exe:
            continue
        cmd = [exe, *cand[1:]]
        code, out = envsetup._run(
            [*cmd, "-c", "import sys;print(sys.version_info[0], sys.version_info[1])"]
        )
        try:
            major, minor = (int(x) for x in out.split()[-2:])
        except ValueError:
            continue
        if code != 0 or major != 3 or not MIN_MINOR <= minor <= MAX_MINOR:
            continue
        if envsetup._run([*cmd, "-c", "import venv, ensurepip"])[0] != 0:
            seen_without_venv = seen_without_venv or cmd
            continue
        return cmd
    if seen_without_venv:
        raise envsetup.EnvError(
            f"{' '.join(seen_without_venv)} has no `venv` module (it makes the environment): "
            f"install it with `{_hint()}`, then run `dlnet env setup` again"
        )
    raise envsetup.EnvError(
        f"no Python {3}.{MIN_MINOR} to {3}.{MAX_MINOR} found (python3, python3.15 ... python3.11): "
        f"install it with `{_hint()}`, then run `dlnet env setup` again"
    )


# ----------------------------------------------------------------------------- the wheel of DLNet


def wheel_spec() -> str:
    """`dlnet[design] @ <url>` of the wheel with the SAME version as the running program."""
    given = os.environ.get(WHEEL_ENV)
    if given:
        url = given if "://" in given else Path(given).expanduser().resolve().as_uri()
        return f"dlnet[design] @ {url}"
    from . import selfmanage

    found: str | None
    try:
        rel = selfmanage.release_for_version(__version__)
        found = selfmanage.wheel_url(rel["assets"])
        digest = selfmanage.wheel_digest(rel)
        why = ""
    except (OSError, selfmanage.SelfManageError) as e:
        found, why = None, f": {e}"
    if not found:
        raise envsetup.EnvError(
            f"cannot find the wheel of DLNet {__version__} on GitHub{why}. Download it, or set "
            f"{WHEEL_ENV}=<path or URL of dlnet-{__version__}-py3-none-any.whl>, and run `dlnet env setup` again"
        )
    # `#sha256=` makes pip check the wheel it downloads against the digest GitHub reports
    return f"dlnet[design] @ {found}" + (f"#sha256={digest}" if digest else "")


# ----------------------------------------------------------------------------- setup


def _free_gb(d: Path) -> float:
    probe = d
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1024**3


_clean_env = envsetup.fresh_env


def _step(name: str, cmd: list[str], log, timeout: float = 3600) -> None:
    log(f"[env] step {name}: {' '.join(cmd)}")
    code, out = envsetup._run(cmd, timeout=timeout, env=_clean_env())
    if code != 0:
        raise envsetup.EnvError(
            f"step '{name}' failed (exit {code}): {out.strip()[-400:]}. Nothing you made was changed; "
            "run `dlnet env setup` again to continue"
        )


def _done_of(d: Path) -> list[dict]:
    """The steps already done: from the partial file, or from the marker of a complete environment."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        return list(json.loads((d / PARTIAL).read_text(encoding="utf-8"))["done"])
    marker = read_marker(d)
    if marker is None:
        return []
    return [{"step": "venv"}, {"step": "torch", "torch": marker.get("torch_wanted"),
                               "wheel": marker.get("wheel")},
            {"step": "dlnet", "version": marker.get("dlnet")}]  # fmt: skip


def _ours(d: Path) -> bool:
    return (d / PARTIAL).exists() or (d / MARKER).exists()


def setup(wheel: str = "auto", index_url: str | None = None, dry_run: bool = False,
          auto: bool = False, check: bool = True, log=print) -> dict:  # fmt: skip
    """`dlnet env setup` of the installed program: build or update `env_dir()`."""
    sc = envsetup.scan()
    pl = envsetup.plan(sc, wheel, index_url)
    d = env_dir()
    out: dict = {"scan": sc, "plan": pl, "installed": False, "dry_run": dry_run, "env_dir": str(d)}
    log(f"[env] {sc['kind']}: {pl['reason']}")
    if (auto or wheel == "auto") and not pl["gpu_wheel"]:
        return {
            **out,
            "skipped": "no GPU wheel is needed here: the installed program already runs on the CPU",
        }
    if auto:
        return {
            **out,
            "skipped": "the installed program never starts a multi-GB install by itself: run `dlnet env setup`",
        }
    if not pl["torch"]:
        raise envsetup.EnvError(
            "no torch version for this wheel: pass --wheel with a tag of `dlnet env plan`"
        )
    need = NEED_GB["gpu" if pl["gpu_wheel"] else "cpu"]
    free = _free_gb(d)
    out.update(need_gb=need, free_gb=round(free, 1))
    if free < need:
        msg = f"{d} needs about {need:.0f} GB free, {free:.1f} GB are free there"
        if not dry_run:
            raise envsetup.EnvError(msg + ": free some space or set DLNET_GPU_ENV to another disk")
        log(f"[env] warning: {msg}")
    py = system_python()
    spec = (
        wheel_spec()
        if (not dry_run or os.environ.get(WHEEL_ENV))
        else (f"dlnet[design] @ <the wheel of the GitHub release v{__version__}>")
    )
    vpy = str(python_of(d))
    cmds = {
        "venv": [*py, "-m", "venv", str(d)],
        "torch": [vpy, "-m", "pip", "install", "--upgrade", f"torch=={pl['torch']}",
                  "--index-url", pl["index"] or envsetup.PYTORCH_INDEX + pl["wheel"],
                  "--extra-index-url", "https://pypi.org/simple"],
        "dlnet": [vpy, "-m", "pip", "install", "--upgrade", spec, "pytest"],
    }  # fmt: skip
    out["commands"] = list(cmds.values())
    if dry_run:
        for name, cmd in cmds.items():
            log(f"[env] would run ({name}): {' '.join(cmd)}")
        log(
            f"[env] about {need:.0f} GB of disk in {d} ({free:.1f} GB free), then a matrix product on the device"
        )
        return out
    if d.exists() and not _ours(d) and any(d.iterdir()):
        raise envsetup.EnvError(
            f"{d} exists and was not made by DLNet (no {MARKER}): move it, or set DLNET_GPU_ENV to another folder"
        )
    done = _done_of(d)
    marker = d / MARKER
    if (
        ({"step": "venv"} in done and not python_of(d).exists())
        or (python_of(d).exists() and envsetup._run([vpy, "-c", "pass"], env=_clean_env())[0] != 0)
        or (python_of(d).exists() and trusted(python_of(d).parent))
    ):
        log(f"[env] the interpreter of {d} is broken: rebuilding the folder DLNet made")
        shutil.rmtree(d)
        done = []
    d.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)  # while it is rebuilt, the installed program runs on the CPU

    def finish(step: str, **info) -> None:
        done.append({"step": step, **info})
        (d / PARTIAL).write_text(json.dumps({"done": done, "time": time.time()}), encoding="utf-8")

    (d / PARTIAL).write_text(json.dumps({"done": done, "time": time.time()}), encoding="utf-8")
    if {"step": "venv"} not in done:
        _step("venv", cmds["venv"], log)
        _close(python_of(d).parent)
        if why := untrusted(d):  # before several GB are downloaded that would never be used
            raise envsetup.EnvError(
                f"{why}, so DLNet would not use this environment: set DLNET_GPU_ENV to a folder of yours on a "
                "disk that keeps permissions (not NTFS or exFAT)"
            )
        finish("venv")
    want_torch = {"step": "torch", "torch": pl["torch"], "wheel": pl["wheel"]}
    if want_torch not in done:
        if check:
            code, text = envsetup._run([*cmds["torch"], "--dry-run"], timeout=300, env=_clean_env())
            if code != 0:
                raise envsetup.EnvError(
                    f"step 'torch' failed: the index {pl['index']} does not offer torch=={pl['torch']} "
                    f"for this machine ({text.strip()[-200:]}); try --wheel with another build"
                )
        _step("torch", cmds["torch"], log)
        finish("torch", torch=pl["torch"], wheel=pl["wheel"])
    want_dlnet = {"step": "dlnet", "version": __version__}
    if want_dlnet not in done:
        _step("dlnet", cmds["dlnet"], log)
        finish("dlnet", version=__version__)
    after = envsetup.probe_torch(python=vpy)
    out.update(installed=True, after=after)
    if pl["gpu_wheel"] and not after.get("available"):
        raise envsetup.EnvError(
            f"step 'verify' failed: torch {after.get('version')} was installed but does not see the device "
            f"({after.get('error') or 'torch.cuda.is_available() is False'}): check the driver"
        )
    out["verified"] = envsetup._matmul(d, python=vpy) if pl["gpu_wheel"] else True
    if not out["verified"]:
        raise envsetup.EnvError(
            "step 'verify' failed: the matrix product on the device did not finish"
        )
    marker.write_text(json.dumps({
        "dlnet": __version__, "torch": after.get("version"), "torch_wanted": pl["torch"],
        "wheel": pl["wheel"], "python": " ".join(py), "time": time.time(),
        "launcher": str(Path(sys.executable).resolve()),
        "gpus": [g["name"] for g in sc["gpus"]],
    }, indent=1), encoding="utf-8")  # fmt: skip
    _close(marker)
    (d / PARTIAL).unlink(missing_ok=True)
    log(f"[env] ready: torch {after.get('version')} on {', '.join(after.get('devices') or ['cpu'])} in {d}; "
        "dlnet now runs there (DLNET_BUNDLED=1 runs the bundled CPU program). A dashboard or MCP "
        "server that is already running must be started again to use the GPU")  # fmt: skip
    return out


def state() -> dict:
    """{"state": none | ready | stale | broken, "marker", "dir", "python"} without importing torch."""
    d = env_dir()
    marker = read_marker(d)
    if marker is None:
        return {"state": "none", "marker": None, "dir": str(d), "python": None}
    vpy = python_of(d)
    st = (
        "broken"
        if not vpy.exists() or untrusted(d)
        else ("ready" if marker.get("dlnet") == __version__ else "stale")
    )
    return {"state": st, "marker": marker, "dir": str(d), "python": str(vpy)}


def ready_python() -> str | None:
    """The interpreter of a complete, trusted environment of this version, else None."""
    s = state()
    return s["python"] if s["state"] == "ready" else None
