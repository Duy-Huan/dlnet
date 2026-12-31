"""Small pieces shared by the command line (dlnet/cli.py and the *_run / *_cli modules).

- one place for the exit codes (`CliError`) and for the progress lines (`log`: stderr);
- argparse validators (`budget_arg`, `positive_int`) so a bad value fails at parse time;
- `add_device_options` / `apply_device`: `--device` / `--amp` for every command that trains;
- `workspace_default`, the early `check_design_inputs`, `welcome`, `info`, `doctor`, `quickstart`
  and the shell `completion` scripts (generated from dlnet/cli_schema.py, no new dependency).

Exit codes (documented in doc/cli.md and doc/user-guide.md):

    0  ok
    1  a check or an action failed (`doctor`, `selfcheck`, `paper`, `colab status`)
    2  usage or input error (bad option, missing file, unknown column)
    3  data error (the file was read but cannot be used: too few rows, no usable column)
    4  no valid candidate (nothing generated, or everything over the size limits / failed)
    5  budget exhausted before a Top-1 existed
  130  interrupted (Ctrl-C)
  141  the reader of a pipe left (`| head`)
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import io
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import unicodedata
from pathlib import Path

OS_RELEASE = Path("/etc/os-release")


def os_family() -> str:
    """windows | macos | fedora (dnf) | debian (apt) | other: what package advice to give."""
    system = platform.system()
    if system == "Windows":
        return "windows"
    if system == "Darwin":
        return "macos"
    try:
        text = OS_RELEASE.read_text(encoding="utf-8").lower()
    except OSError:
        text = ""
    ids = {
        w
        for line in re.findall(r"^id(?:_like)?=\"?([^\n\"]*)", text, re.MULTILINE)
        for w in line.split()
    }
    if ids & {"fedora", "rhel", "centos"}:
        return "fedora"
    return "debian" if ids & {"debian", "ubuntu"} else "other"


def command_line(*argv) -> str:
    """A command as a person can copy it: quoted for the shell of this system."""
    words = [str(a) for a in argv]
    if sys.platform == "win32":
        return subprocess.list2cmdline(words)
    return shlex.join(words)


def ascii_letters(text: str) -> str:
    """`text` with the letters that names of branches and packages can hold: accents are taken off, a
    letter without an ASCII form is left out."""
    plain = text.replace("\u0111", "d").replace(
        "\u0110", "D"
    )  # d with a stroke has no accent to lose
    return unicodedata.normalize("NFKD", plain).encode("ascii", "ignore").decode()


def utf8_output() -> None:
    """What DLNet prints is UTF-8, also into a pipe or a file on Windows, where Python takes the old
    code page of the system: a path or a column name with a letter outside it stopped the command
    (BUG-087). The Python programs started from here read and write UTF-8 too."""
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and codecs.lookup(stream.encoding).name != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def child_env() -> dict:
    """Environment for a program DLNet starts (an agent CLI, git, the file manager, a package manager).

    The frozen bundle's bootloader points LD_LIBRARY_PATH at its own libraries; a child that
    inherited it loaded the older bundled libstdc++/libssl instead of the system's and could fail to
    start. Restore the user's value (kept in LD_LIBRARY_PATH_ORIG) or drop the variable.
    """
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        orig = env.pop("LD_LIBRARY_PATH_ORIG", None)
        if orig is None:
            env.pop("LD_LIBRARY_PATH", None)
        else:
            env["LD_LIBRARY_PATH"] = orig
    return env


EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_DATA, EXIT_NO_CANDIDATE, EXIT_BUDGET = 0, 1, 2, 3, 4, 5
EXIT_INTERRUPTED = 130  # 128 + SIGINT
EXIT_PIPE = 141  # 128 + SIGPIPE, as other programs whose reader left
EXIT_CODES = {
    EXIT_OK: "ok",
    EXIT_FAIL: "a check or an action failed",
    EXIT_USAGE: "usage or input error",
    EXIT_DATA: "data error",
    EXIT_NO_CANDIDATE: "no valid candidate",
    EXIT_BUDGET: "budget exhausted before a Top-1",
}


class CliError(SystemExit):
    """`SystemExit` that carries a message AND an exit code (see the table above).

    `str(e)` is the message, so callers and tests can match on it; `main()` prints it to stderr."""

    def __init__(self, message: str, code: int = EXIT_USAGE, error_id: str | None = None):
        from .errors import lookup

        if error_id is not None:
            lookup(error_id)  # a typo in an id fails here, not in front of a user
        super().__init__(message)
        self.message = message
        self.code = code
        self.error_id = error_id


def read_json_object(path) -> dict:
    """The JSON object in a file of a run or package (`leaderboard.json`, `config.yaml`). A cut or edited
    file is a one-line error that names it."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:  # JSONDecodeError, UnicodeDecodeError
        raise CliError(
            f"{path} is damaged, it is not JSON ({e})", error_id="E-INPUT-INVALID"
        ) from None
    if not isinstance(data, dict):
        raise CliError(f"{path} is damaged: no JSON object in it", error_id="E-INPUT-INVALID")
    return data


def stdout_gone(after_error: bool = False) -> bool:
    """Whether the reader of stdout has left (`dlnet zoo | head -1`); what is still buffered is then
    dropped, so Python does not complain about it at exit. False when stdout itself is fine: a broken
    pipe came from somewhere else (a child process, the MCP stdio server, which moves stdout to stderr).

    `after_error`: a BrokenPipeError was raised. An unbuffered stdout (PYTHONUNBUFFERED) keeps nothing to
    flush, so the pipe is asked. Without an error it is not: a reader may leave after it got everything."""
    if sys.stdout is sys.stderr:
        return False
    try:
        sys.stdout.flush()
        if not after_error or not _reader_left(sys.stdout):
            return False
    except BrokenPipeError:
        pass
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, sys.stdout.fileno())
    os.close(devnull)
    return True


def _reader_left(stream) -> bool:
    import select

    if not hasattr(select, "poll"):  # pragma: no cover - windows
        return False
    try:
        p = select.poll()
        p.register(stream.fileno(), 0)  # POLLERR is always reported
        return any(event & select.POLLERR for _, event in p.poll(0))
    except (OSError, ValueError):  # a stream without a file (a test, an embedding program)
        return False


@contextlib.contextmanager
def sigterm_as_interrupt():
    """Make SIGTERM take the Ctrl-C path while a server runs, so its `finally` cleanup stops the
    jobs it started (a plain SIGTERM killed the server and left `dlnet design` children running).
    Only the main thread can install a handler; elsewhere this does nothing."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum, frame):
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def log(message: str = "") -> None:
    """A progress line ([tag] text): stderr, so stdout carries only the result (--json)."""
    print(message, file=sys.stderr)


@contextlib.contextmanager
def logs_to_stderr():
    """Send everything printed to stdout by the library (core, search, ...) to stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


# ---------------------------------------------------------------- budget and counts

_BUDGET_UNITS = {"s": 1, "m": 60, "h": 3600}
BUDGET_HELP = (
    "wall clock: 90s, 10m, 2h, 1h30m (a bare number such as 300 means seconds) or training "
    "epochs: 400ep (reproducible)"
)


def parse_budget_mode(s: str) -> tuple[float, str]:
    """(value, 'time' | 'work'): seconds for 90s / 5m / 2h / 1h30m / 300, epochs for 400ep."""
    text = str(s).strip().lower()
    bad = CliError(
        f"bad --budget {s!r} (use e.g. 90s, 5m, 2h, 1h30m, or 400ep for a number of epochs; "
        "a bare number means seconds)",
        error_id="E-BUDGET-BAD",
    )
    if re.fullmatch(r"\d+(?:\.\d+)?(?:s|m|h)?", text) or re.fullmatch(r"\d+(?:\.\d+)?ep", text):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(s|m|h|ep)?", text)
        unit = m.group(2) or "s"
        value, mode = (float(m.group(1)), "work") if unit == "ep" else (
            float(m.group(1)) * _BUDGET_UNITS[unit], "time")  # fmt: skip
    elif re.fullmatch(r"(?:\d+(?:\.\d+)?[hms])+", text):  # 1h30m, 2m30s
        value = sum(
            float(n) * _BUDGET_UNITS[u] for n, u in re.findall(r"(\d+(?:\.\d+)?)([hms])", text)
        )
        mode = "time"
    else:
        raise bad
    if value <= 0:
        raise CliError(f"bad --budget {s!r}: it must be greater than 0", error_id="E-BUDGET-ZERO")
    return value, mode


def budget_arg(s: str) -> str:
    """argparse `type=`: validates the budget and keeps the text (the run echoes `5m = 300s`)."""
    try:
        parse_budget_mode(s)
    except CliError as e:
        raise argparse.ArgumentTypeError(e.message.replace("bad --budget ", "")) from None
    return s


def describe_budget(text: str) -> str:
    """`5m = 300s`, `400ep = 400 epochs`."""
    value, mode = parse_budget_mode(text)
    return f"{text} = {value:g} epochs" if mode == "work" else f"{text} = {value:g}s"


def positive_int(s: str) -> int:
    """argparse `type=`: an integer >= 1."""
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {s!r} (a whole number)") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"{s!r}: it must be at least 1")
    return v


def not_negative(s: str) -> float:
    """argparse `type=`: a number >= 0."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {s!r}") from None
    if not 0 <= v < float("inf"):
        raise argparse.ArgumentTypeError(f"{s!r}: it must be a number, 0 or more")
    return v


def env_default(name: str, default):
    """The environment variable `name` when it is set and not empty, else `default`."""
    return os.environ.get(name) or default


def workspace_default() -> str:
    """$DLNET_WORKSPACE, else the current folder."""
    return env_default("DLNET_WORKSPACE", ".")


WORKSPACE_HELP = "the workspace folder (default: $DLNET_WORKSPACE, else the current folder)"


# ---------------------------------------------------------------- device options

DEVICE_HELP = "auto (CUDA GPU, else Apple MPS, else CPU) | cpu | cuda | cuda:1 | mps"
AMP_HELP = "mixed precision: auto = bf16 (or fp16) on a CUDA GPU, float32 elsewhere"


def add_device_options(p) -> None:
    """`--device` and `--amp` (default from $DLNET_DEVICE) for a command that trains."""
    p.add_argument("--device", default=env_default("DLNET_DEVICE", "auto"),
                   help=DEVICE_HELP + " (env DLNET_DEVICE)")  # fmt: skip
    p.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"], help=AMP_HELP)


@contextlib.contextmanager
def apply_device(args, cpu_only: str | None = None):
    """Set core.DEVICE / core.AMP for every Trainer of the command; restore them afterwards.

    `cpu_only="gan"`: a command whose loops run on the CPU; a GPU request is reported, not used."""
    from . import core

    try:
        dev = core.pick_device(getattr(args, "device", "auto"))
    except ValueError as e:
        raise CliError(f"--device: {e}", error_id="E-DEVICE-BAD") from None
    amp = getattr(args, "amp", "auto")
    if cpu_only and dev.type != "cpu":
        log(f"[device] {cpu_only} trains on the CPU in this version; --device {dev} is ignored")
        dev = core.pick_device("cpu")
    saved = core.DEVICE, core.AMP
    core.DEVICE, core.AMP = str(dev), amp
    try:
        yield dev, core.amp_dtype(dev, amp)
    finally:
        core.DEVICE, core.AMP = saved
