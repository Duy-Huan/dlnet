"""Hand-over of the installed program to its GPU environment (BUG-028).

When the frozen program (rpm, deb, exe) starts and `dlnet env setup` has made the environment
(`dlnet/gpuenv.py`), every command except the ones in `BUNDLED_COMMANDS` is run again in that
environment: `os.execve` on POSIX (same process, same pid, same signals), a child process with the
same exit code on Windows. The check is one small file read: it imports neither torch nor the rest
of DLNet, and it never stops the program from starting: whatever is wrong with the environment
(unreadable marker, missing or foreign interpreter) gives ONE line on stderr and the bundled program
runs. stdout is never written (MCP stdio and `--json` depend on it).

`DLNET_BUNDLED=1` keeps the bundled program; `dlnet env`, `update`, `uninstall`, `doctor`, `version`,
`completion` and `run-script` always stay in it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BUNDLED_COMMANDS = ("env", "update", "uninstall", "doctor", "version", "completion", "run-script")
BUNDLED_FLAGS = ("--version", "-V", "-h", "--help")
MARKER = "dlnet-gpu.json"  # gpuenv.MARKER (literal: this module must stay light)
LAUNCHER_ENV = "DLNET_LAUNCHER"  # gpuenv.LAUNCHER_ENV: the installed program that handed over


def _say(msg: str) -> None:
    print(f"dlnet: {msg}", file=sys.stderr)


def command_of(argv: list[str]) -> str | None:
    """The sub-command: the first argument that is not an option."""
    return next((a for a in argv if not a.startswith("-")), None)


def gpu_dir() -> Path:
    given = os.environ.get("DLNET_GPU_ENV")
    return Path(given).expanduser() if given else Path.home() / ".dlnet" / "gpu"


def _untrusted(path: Path) -> str | None:
    """Why a path of the environment must not be used (the same rule as gpuenv.trusted)."""
    if os.name == "nt":  # pragma: no cover - windows
        return None
    import stat

    try:
        st = path.lstat()
    except OSError as e:
        return f"cannot be read ({e.strerror})"
    if st.st_uid != os.getuid():
        return "belongs to another user"
    if not stat.S_ISLNK(st.st_mode) and st.st_mode & stat.S_IWOTH:
        return "is writable by everybody"
    return None


def _child_env() -> dict:
    from .cli_util import child_env

    env = child_env()
    for key in [k for k in env if k.startswith("_PYI_")] + [
        "PYTHONHOME",
        "_MEIPASS2",
        "PYTHONPATH",
    ]:
        env.pop(key, None)  # the bootloader's variables mean nothing to a plain Python, and a
        # PYTHONPATH of the user would put foreign code before the environment's own packages
    env.setdefault("PYTHONUTF8", "1")  # as the frozen program itself (packaging/dlnet.spec)
    env[LAUNCHER_ENV] = str(Path(sys.executable).resolve())  # who handed over (gpuenv.launcher)
    return env


def _run_windows(cmd: list[str], env: dict) -> None:  # pragma: no cover - windows
    import signal
    import subprocess

    old = signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the child, not this process
    try:
        rc = subprocess.call(cmd, env=env)
    finally:
        signal.signal(signal.SIGINT, old)
    sys.exit(rc)


def maybe(argv: list[str] | None = None) -> None:
    """Run `argv` in the GPU environment and not return; return when the bundled program must run."""
    if not getattr(sys, "frozen", False) or os.environ.get("DLNET_BUNDLED"):
        return
    argv = list(sys.argv[1:] if argv is None else argv)
    d = gpu_dir()
    marker = d / MARKER
    if not marker.exists():
        return
    cmd = command_of(argv)
    if cmd is None or cmd in BUNDLED_COMMANDS or any(a in BUNDLED_FLAGS for a in argv):
        return
    from . import __version__

    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        version = data["dlnet"]
    except (OSError, ValueError, KeyError, TypeError):
        _say(f"the GPU environment marker {marker} cannot be read: running the bundled CPU program "
             "(`dlnet env setup` makes it again)")  # fmt: skip
        return
    if version != __version__:
        _say(f"the GPU environment is for dlnet {version}, this is {__version__}: running the bundled "
             "CPU program; `dlnet env setup` updates the GPU environment")  # fmt: skip
        return
    python = d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    for path in (marker, python, python.parent):
        why = _untrusted(path)
        if why:
            _say(f"{path} {why}: not using the GPU environment, running the bundled CPU program")
            return
    if not python.exists():
        _say(f"the interpreter {python} of the GPU environment is missing: running the bundled CPU "
             "program (`dlnet env setup` makes it again)")  # fmt: skip
        return
    # -P: `-m` would put the current folder first on sys.path, which the frozen program never did (a
    # user's folder with a `dlnet/` package or a `random.py` would run instead of DLNet / the stdlib)
    full = [str(python), "-P", "-m", "dlnet", *argv]
    env = _child_env()
    if os.name == "nt":  # pragma: no cover - windows
        _run_windows(full, env)
    try:
        os.execve(str(python), full, env)
    except OSError as e:
        _say(f"cannot start {python} ({e.strerror}): running the bundled CPU program")
