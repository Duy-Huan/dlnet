"""The machine's accelerators and the PyTorch build that fits them: `dlnet env scan | plan | setup | status`.

The container image carries a small CPU PyTorch. On a machine with a GPU, `setup` looks at what the
host really has (nvidia-smi: GPU names, memory, driver, the highest CUDA the driver runs; ROCm;
Apple MPS), picks the matching wheel index (cpu | cu126 | cu130 | cu132 | cu134 | rocm7.2, see WHEEL_TABLE), checks that the index has the
version DLNet runs, installs it into a folder of its own (`DLNET_ENV_DIR`, in the container
`/workspace/.env`, a volume, so it survives a restart) and runs a matrix product on the device to
prove it works. Every DLNet process, and every training it starts, puts that folder first on
`sys.path` / `PYTHONPATH`; nothing in the image is modified, and deleting the folder goes back to CPU.

Nothing here needs a GPU to be tested: every outside program (nvidia-smi, rocminfo, pip, python) goes
through `_run`, which the tests replace with fakes.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from . import cli_util

MARKER = "dlnet-env.json"
STAGING = ".dlnet-new"  # in the env folder: a new torch until it is checked
PYTORCH_INDEX = "https://download.pytorch.org/whl/"
# The one table of GPU wheels, newest first: (the CUDA version the driver must run, the wheel tag,
# the torch version of that build). Checked against download.pytorch.org by
# scripts/verify_torch_wheels.py; tests fail when its first row is not the torch pin of
# requirements.txt, so a torch bump cannot leave it behind (BUG-023). The first row the driver
# can run is chosen; a row may carry an older torch than DLNet pins.
WHEEL_TABLE = (
    (13.4, "cu134", "2.15.0"),
    (13.2, "cu132", "2.15.0"),
    (13.0, "cu130", "2.14.1"),
    (12.6, "cu126", "2.14.1"),
)
ROCM_TAG, ROCM_TORCH = "rocm7.2", "2.14.1"  # no ROCm index has the pin yet; the newest is chosen
DLNET_TORCH = WHEEL_TABLE[0][2]  # the torch DLNet is tested with (requirements.txt)
MIN_CUDA = WHEEL_TABLE[-1][0]
WHEELS = ("auto", "cpu", *(row[1] for row in WHEEL_TABLE), ROCM_TAG)
_CUDA_RE = re.compile(r"CUDA\s+(?:UMD\s+)?Version\s*:\s*(\d+\.\d+)", re.IGNORECASE)


class EnvError(Exception):
    """A setup step failed; the message says which and what to do."""


def _run(cmd: list[str], timeout: float = 30, env: dict | None = None) -> tuple[int, str]:
    """(exit code, stdout + stderr); (127, '') when the program does not exist."""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=cli_util.child_env() if env is None else env,
            # a neutral folder, never the workspace: a `torch.py` a client planted there must not be
            # imported by a `python -c` probe (BUG-324); no probe depends on the working directory
            cwd=tempfile.gettempdir(),
            check=False,
        )
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s: {' '.join(cmd[:3])}"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def env_dir() -> Path:
    """Where the torch build for this machine lives (DLNET_ENV_DIR; the container: /workspace/.env)."""
    given = os.environ.get("DLNET_ENV_DIR")
    if given:
        return Path(given).expanduser()
    if os.environ.get("DLNET_CONTAINER"):
        return Path("/workspace/.env")
    return Path.home() / ".dlnet" / "env"


def activate() -> bool:
    """Put the env folder first on sys.path (called when `dlnet` is imported, before torch is)."""
    d = env_dir()
    if (d / MARKER).exists() and str(d) not in sys.path:
        sys.path.insert(0, str(d))
        return True
    return False


def child_env() -> dict:
    """PYTHONPATH for the training and prediction processes DLNet starts, so they use the same torch."""
    d = env_dir()
    if not (d / MARKER).exists():
        return {}
    old = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": str(d) + (os.pathsep + old if old else "")}


# ----------------------------------------------------------------------------- scanning


def scan_nvidia() -> dict:
    """GPUs from nvidia-smi: [{index, name, memory_mb, driver}] and the highest CUDA the driver runs."""
    code, out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                      "--format=csv,noheader,nounits"])  # fmt: skip
    if code != 0:
        return {"gpus": [], "cuda_max": None, "error": None if code == 127 else out.strip()[:200]}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            gpus.append({"index": int(parts[0]), "name": parts[1],
                         "memory_mb": int(float(parts[2])) if re.match(r"^[\d.]+$", parts[2]) else None,
                         "driver": parts[3]})  # fmt: skip
    cuda = None
    for extra in ([], ["--version"], ["-q"]):  # header (old and new wording), --version, -q
        cuda = parse_cuda_version(_run(["nvidia-smi", *extra])[1])
        if cuda is not None:
            break
    return {"gpus": gpus, "cuda_max": cuda, "error": None}


def parse_cuda_version(text: str) -> float | None:
    """The CUDA version a driver runs from any nvidia-smi output: `CUDA Version: 12.8`, the newer
    `CUDA UMD Version: 13.5` / `CUDA UMD version    : 13.5`, in any case (BUG-022)."""
    m = _CUDA_RE.search(text)
    return float(m.group(1)) if m else None


def scan_rocm() -> dict:
    code, out = _run(["rocminfo"])
    names = sorted(set(re.findall(r"Name:\s+(gfx\w+)", out))) if code == 0 else []
    return {"gpus": [{"index": i, "name": n} for i, n in enumerate(names)]}


def scan_mps() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def torch_version() -> str | None:
    """The version of torch that would be imported, without importing it (without the +cu tag)."""
    with contextlib.suppress(metadata.PackageNotFoundError):
        return metadata.version("torch").split("+")[0]
    return None


def installed_program() -> bool:
    """True in the installed program (rpm/deb/exe) and in a server it handed over to its GPU
    environment (`gpuenv.launcher`): there the environment is `~/.dlnet/gpu`, not `env_dir()`."""
    if getattr(sys, "frozen", False):
        return True
    from . import gpuenv

    return gpuenv.launcher() is not None


def scan() -> dict:
    nv, rc = scan_nvidia(), scan_rocm()
    kind = "cuda" if nv["gpus"] else "rocm" if rc["gpus"] else "mps" if scan_mps() else "cpu"
    return {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version(),
            "kind": kind, "gpus": nv["gpus"] or rc["gpus"], "cuda_max": nv["cuda_max"],
            "nvidia_error": nv["error"], "mps": scan_mps(), "torch": torch_version(),
            "env_dir": str(_where())}  # fmt: skip


def _where() -> Path:
    """The folder `env setup` fills: the GPU environment of the installed program, else `env_dir()`."""
    if installed_program():
        from . import gpuenv

        return gpuenv.env_dir()
    return env_dir()


@contextlib.contextmanager
def _python_c(code: str, python: str | None = None):
    """The command that runs `code` in a Python. The installed program has no separate Python
    (`sys.executable` is `dlnet` itself: `dlnet -c` is a usage error, BUG-025), so there the code
    goes to a temporary file that `run-script` runs with the bundled interpreter. `python` is a real
    interpreter (the GPU environment's): `-c` works there."""
    # -P: never put the current folder on sys.path, so a `torch.py` / `sitecustomize.py` a client
    # wrote in the server's working directory (the workspace) is not imported (BUG-324). The probes
    # also run from a folder no client can write (`cwd` of `_run`); -P needs the server's own
    # interpreter, so the external `python` relies on that cwd.
    guard = ["-P"] if sys.version_info >= (3, 11) else []
    if python:
        yield [python, "-c", code]
        return
    if not getattr(sys, "frozen", False):
        yield [sys.executable, *guard, "-c", code]
        return
    with tempfile.TemporaryDirectory(prefix="dlnet-env-") as tmp:
        script = Path(tmp) / "probe.py"
        script.write_text(code + "\n", encoding="utf-8")
        yield [sys.executable, "run-script", str(script)]


def fresh_env() -> dict:
    """The environment of a program started for the GPU environment: no bundle or Python variables."""
    env = cli_util.child_env()
    for key in [k for k in env if k.startswith("_PYI_")] + [
        "PYTHONPATH",
        "PYTHONHOME",
        "_MEIPASS2",
    ]:
        env.pop(key, None)
    return env


def probe_torch(extra_path: Path | None = None, python: str | None = None) -> dict:
    """What a fresh Python with the env folder first really gets from torch: version, CUDA build, device."""
    code = ("import json,torch;d=torch.cuda.is_available();"
            "print(json.dumps({'version':torch.__version__,'cuda_build':torch.version.cuda,'hip_build':getattr(torch.version,'hip',None),"
            "'available':d,'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],"
            "'mps':bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())}))")  # fmt: skip
    env = dict(os.environ)
    d = extra_path or env_dir()
    if python:  # the GPU environment's own interpreter: it needs nothing from this process
        env = fresh_env()
    elif (d / MARKER).exists() or extra_path:
        env["PYTHONPATH"] = str(d) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    with _python_c(code, python) as cmd:
        c, out = _run(cmd, timeout=180, env=env)
    if c != 0:
        return {"error": out.strip()[-300:] or "torch could not be imported"}
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": out.strip()[-300:]}


# ----------------------------------------------------------------------------- planning


def plan(sc: dict | None = None, wheel: str = "auto", index_url: str | None = None) -> dict:
    """Which wheel to install for this machine, and why."""
    sc = sc or scan()
    pin = sc.get("torch") or torch_version()
    if wheel not in WHEELS:
        raise EnvError(f"unknown wheel {wheel!r}: the valid ones are {', '.join(WHEELS)}")
    reason = None
    if wheel == "auto":
        if sc["kind"] == "cuda":
            cm = sc.get("cuda_max")
            row = next((r for r in WHEEL_TABLE if cm is not None and cm >= r[0]), None)
            if row:
                wheel, pin = row[1], row[2]
                reason = f"NVIDIA driver runs CUDA {cm}: wheel {wheel}"
            elif cm is None:
                wheel = "cpu"
                reason = ("could not read the CUDA version of the NVIDIA driver (nvidia-smi); CPU "
                          "wheel for now, choose a build with --wheel")  # fmt: skip
            else:
                wheel = "cpu"
                reason = (f"NVIDIA driver {sc['gpus'][0].get('driver')} runs CUDA {cm}: a GPU build needs "
                          f"a driver that runs CUDA {MIN_CUDA} or newer (update the driver); CPU wheel for now")  # fmt: skip
        elif sc["kind"] == "rocm":
            wheel, pin, reason = ROCM_TAG, ROCM_TORCH, "AMD ROCm GPU found"
        elif sc["kind"] == "mps":
            wheel, reason = "cpu", "Apple silicon: the default wheel includes MPS"
        else:
            wheel, reason = "cpu", "no GPU found"
    else:
        reason = "chosen with --wheel"
        pin = next(
            (r[2] for r in WHEEL_TABLE if r[1] == wheel), ROCM_TORCH if wheel == ROCM_TAG else pin
        )
    if pin != DLNET_TORCH and wheel != "cpu":
        reason += (
            f" (torch {pin}, the newest build for this driver; DLNet is tested with {DLNET_TORCH})"
        )
    # macOS wheels (with MPS) come from PyPI, not from the CPU index
    index = index_url or (None if sc["kind"] == "mps" and wheel == "cpu" else PYTORCH_INDEX + wheel)
    return {"wheel": wheel, "index": index, "torch": pin, "reason": reason, "kind": sc["kind"],
            "env_dir": sc["env_dir"], "gpu_wheel": wheel != "cpu"}  # fmt: skip


def current_build(probe: dict) -> str | None:
    if probe.get("error"):
        return None
    if probe.get("cuda_build"):
        return "cu" + probe["cuda_build"].replace(".", "")
    if probe.get("hip_build"):
        return "rocm" + probe["hip_build"].rsplit(".", 1)[0]
    return "cpu"


def satisfied(pl: dict, probe: dict) -> bool:
    """The torch a fresh Python gets already is the build the plan wants (and sees the device)."""
    if probe.get("error"):
        return False
    if not pl["gpu_wheel"]:
        return True
    return bool(probe.get("available"))


def pip_cmd(pl: dict, target: Path, dry_run: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(target), "--upgrade",
           f"torch=={pl['torch']}"]  # fmt: skip
    if pl["index"]:
        cmd += ["--index-url", pl["index"], "--extra-index-url", "https://pypi.org/simple"]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def _version_tuple(v: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", (v or "").split("+")[0])[:3])


def _already_good(pl: dict, probe: dict, explicit: bool) -> bool:
    """Nothing to install: torch is the planned build, or (without an explicit --wheel) any GPU build
    that sees the device and is not older than the planned torch (2.15.0+cu132 on a driver that
    could run cu134 stays: it would be several GB for nothing)."""
    if current_build(probe) == pl["wheel"] and (not pl["gpu_wheel"] or probe.get("available")):
        return True
    return bool(
        not explicit
        and pl["gpu_wheel"]
        and probe.get("available")
        and current_build(probe) not in (None, "cpu")
        and _version_tuple(probe.get("version")) >= _version_tuple(pl["torch"])
    )


def setup(wheel: str = "auto", index_url: str | None = None, dry_run: bool = False, auto: bool = False,
          check: bool = True, log=print) -> dict:  # fmt: skip
    """Install the torch that fits this machine into the env folder. `dry_run` only prints the plan;
    `auto` does nothing (and says why) unless there is a GPU and torch does not already use it."""
    if getattr(sys, "frozen", False):  # the installed program: a virtual environment (BUG-028)
        from . import gpuenv

        return gpuenv.setup(wheel, index_url, dry_run, auto, check, log)
    if (
        installed_program()
    ):  # a server inside the environment cannot rebuild the folder it runs from
        raise EnvError("this process runs inside the GPU environment: run `dlnet env setup` in a "
                       "terminal (the installed program makes the environment), then start the "
                       "dashboard or MCP server again")  # fmt: skip
    sc = scan()
    pl = plan(sc, wheel, index_url)
    out: dict = {"scan": sc, "plan": pl, "installed": False, "dry_run": dry_run}
    log(f"[env] {sc['kind']}: {pl['reason']}")
    if auto and not pl["gpu_wheel"]:
        return {**out, "skipped": "no GPU wheel is needed here"}
    if not pl["torch"]:
        raise EnvError("torch is not installed: install DLNet's requirements first")
    if dry_run:
        out["command"] = pip_cmd(pl, env_dir())
        log("[env] would run: " + " ".join(out["command"]))
        return out
    probe = probe_torch()
    out["before"] = probe
    if _already_good(pl, probe, explicit=wheel != "auto"):
        return {**out, "skipped": f"torch {probe.get('version')} already uses this device"}  # fmt: skip
    if check:
        code, text = _run(pip_cmd(pl, env_dir(), dry_run=True), timeout=300)
        if code != 0:
            _need_pip(text)
            raise EnvError(f"the index {pl['index']} does not offer torch=={pl['torch']} for this machine "
                           f"({text.strip()[-200:]}); try --wheel with another build")  # fmt: skip
    target = env_dir()
    log(
        f"[env] installing torch=={pl['torch']} ({pl['wheel']}) into {target} (a few GB for CUDA; keep this running)"
    )
    new = target / STAGING
    shutil.rmtree(new, ignore_errors=True)  # of a setup that was killed
    new.mkdir(parents=True)
    try:
        after = _install(pl, new)
        (target / MARKER).unlink(missing_ok=True)  # while the folders are moved, no DLNet uses it
        _move_in(new, target)
    except EnvError as e:
        if not (target / MARKER).exists():
            raise
        raise EnvError(f"{e}. The environment in {target} is still the one from before") from None
    finally:
        shutil.rmtree(new, ignore_errors=True)
    out.update(installed=True, after=after, verified=True)
    (target / MARKER).write_text(json.dumps({"wheel": pl["wheel"], "torch": pl["torch"], "index": pl["index"],
                                             "time": time.time(), "gpus": [g["name"] for g in sc["gpus"]]},
                                            indent=1), encoding="utf-8")  # fmt: skip
    log(
        f"[env] ready: torch {after.get('version')} on {', '.join(after.get('devices') or ['cpu'])}"
    )
    return out


def _need_pip(text: str) -> None:
    """An environment made by uv has no pip: say that, not that the wheel index is wrong."""
    if "No module named pip" in text:
        raise EnvError(f"this Python has no pip ({sys.executable}): add it with `{sys.executable} -m ensurepip` "
                       f"or `uv pip install --python {sys.executable} pip`, then run `dlnet env setup` again")  # fmt: skip


def _install(pl: dict, new: Path) -> dict:
    """Install the planned torch into the empty folder `new`, check it there on the device and return
    what a fresh Python gets from it. Raises EnvError; the environment in use is not touched."""
    code, text = _run(pip_cmd(pl, new), timeout=3600)
    if code != 0:
        _need_pip(text)
        raise EnvError("pip failed: " + text.strip()[-400:])
    after = probe_torch(new)
    if pl["gpu_wheel"] and not after.get("available"):
        raise EnvError(f"torch {after.get('version')} was installed but does not see the device "
                       f"({after.get('error') or 'torch.cuda.is_available() is False'}): check the driver, and that the "
                       "container was started with the GPU (podman --device nvidia.com/gpu=all)")  # fmt: skip
    if pl["gpu_wheel"] and not _matmul(new):
        raise EnvError(
            f"torch {after.get('version')} failed a matrix product on the device: check the driver and GPU build"
        )
    return after


def _move_in(new: Path, target: Path) -> None:
    """Move the checked packages from `target/STAGING` to `target`, each over the old one of its name
    (as `pip --target --upgrade` does). A rename in one folder also works when `target` is a volume."""
    for item in new.iterdir():
        old = target / item.name
        if old.is_dir() and not old.is_symlink():
            shutil.rmtree(old)
        else:
            old.unlink(missing_ok=True)
        item.rename(old)


def _matmul(target: Path, python: str | None = None) -> bool:
    code = "import torch;a=torch.randn(256,256,device='cuda');print(float((a@a).sum().isfinite()))"
    env = fresh_env() if python else dict(os.environ, PYTHONPATH=str(target))
    with _python_c(code, python) as cmd:
        c, out = _run(cmd, timeout=180, env=env)
    return c == 0 and out.strip().endswith("1.0")


def status() -> dict:
    """The scan, the plan, the env folder's marker and what torch really is when started fresh."""
    sc = scan()
    pl = plan(sc)
    marker = None
    with contextlib.suppress(OSError, ValueError):
        marker = json.loads((env_dir() / MARKER).read_text(encoding="utf-8"))
    extra: dict = {}
    python = None
    if installed_program():  # the GPU environment of the installed program, if any
        from . import gpuenv

        extra["gpu_env"] = gpuenv.state()
        marker = extra["gpu_env"]["marker"]
        python = gpuenv.ready_python()
    probe = probe_torch(python=python)
    return {"scan": sc, "plan": pl, "marker": marker, "torch": probe, "build": current_build(probe),
            "ready": satisfied(pl, probe), "env_dir": str(_where()), **extra}  # fmt: skip


def pick_gpu(busy: list[str | None], count: int) -> str | None:
    """The GPU with the fewest trainings of `busy` (their devices): 'cuda:N'; None with a single GPU."""
    if count < 2:
        return None
    load = [sum(1 for d in busy if d == f"cuda:{i}") for i in range(count)]
    return f"cuda:{load.index(min(load))}"
