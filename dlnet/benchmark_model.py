"""The user's own network inside a benchmark (`dlnet benchmark --model mymodel.py:Net`).

The user's file is plain PyTorch: a class or a function. DLNet never imports it in its own process:
`make_package` copies a package of the benchmark (the data recipe, split and preprocessing of the
baselines), puts the file next to `benchmark_wrapper.py` (written as `model.py`) and seals it, so
the file runs in the trial process, as `dlnet trials` runs every `train.py`. `preflight` runs one
forward and backward pass of that package on a real batch in a throwaway copy; `measure` counts
parameters and FLOPs the same way for every network. The interface a file must follow is written
once, in `INTERFACE`, which the docs and `dlnet benchmark --template` print.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import jsonsafe, manifest, service
from .service import ServiceError
from .trials import FLAGS, IGNORE

HERE = Path(__file__).resolve().parent
KINDS = ("tabular", "image", "hsi", "series")
SKIP = shutil.ignore_patterns(
    "model.pt", "preprocess.json", "predictions.*", "__pycache__", "*.pyc", "tests", "model.pt2",
    "architecture.svg", "report.md",
)  # fmt: skip

INTERFACE = """\
Your file is plain PyTorch. No base class, no `import dlnet`.

    FILE.py:Name     Name is a class (an nn.Module) or a function that returns an nn.Module.
    Name(in_dim, out_dim)   the first two positional arguments; or keyword arguments, by name:
                     in_dim, out_dim, input_shape (the shape of ONE sample, a tuple) and any
                     other argument you declare and give with --model-arg key=value.
    forward(x)       x is the batch the data plugin builds, the same for every network:
                       tabular   (batch, features)            in_dim = features
                       image     (batch, channels, H, W)      in_dim = channels
                       series    (batch, channels, time)      in_dim = channels
                       hsi       (batch, bands, patch, patch) in_dim = bands (after PCA)
                     Return ONE tensor of raw scores: (batch, out_dim). No softmax at the end:
                     training applies cross-entropy to the scores itself. Regression: out_dim is 1.
"""

_TEMPLATES = {
    "tabular": '''\
import torch
from torch import nn


class Net(nn.Module):
    """x: (batch, features) -> (batch, out_dim)."""

    def __init__(self, in_dim, out_dim, width=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, x):
        return self.body(x)
''',
    "image": '''\
import torch
from torch import nn


class Net(nn.Module):
    """x: (batch, channels, H, W) -> (batch, out_dim). Works for any image size."""

    def __init__(self, in_dim, out_dim, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_dim, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Linear(2 * width, out_dim)

    def forward(self, x):
        return self.head(self.features(x))
''',
    "series": '''\
import torch
from torch import nn


class Net(nn.Module):
    """x: (batch, channels, time) -> (batch, out_dim). Works for any length."""

    def __init__(self, in_dim, out_dim, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_dim, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, 2 * width, 5, padding=2), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Linear(2 * width, out_dim)

    def forward(self, x):
        return self.head(self.features(x))
''',
    "hsi": '''\
import torch
from torch import nn


class Net(nn.Module):
    """A small 3-D CNN. x: (batch, bands, patch, patch) -> (batch, out_dim).

    The cube has one channel for the 3-D convolutions, so the bands become the depth axis."""

    def __init__(self, in_dim, out_dim, width=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, width, (7, 3, 3), padding=(3, 1, 1)), nn.BatchNorm3d(width), nn.ReLU(),
            nn.Conv3d(width, 2 * width, (5, 3, 3), padding=(2, 1, 1)), nn.BatchNorm3d(2 * width),
            nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten(),
        )
        self.head = nn.Linear(2 * width, out_dim)

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))
''',
}


def template(kind: str) -> str:
    """A working file for one data kind (printed by `dlnet benchmark --template KIND`)."""
    if kind not in _TEMPLATES:
        raise ServiceError(
            f"no template for {kind!r}: one of {', '.join(KINDS)}", error_id="E-ARGS-INVALID"
        )
    return _TEMPLATES[kind]


def parse_ref(text: str, base: Path | None = None) -> tuple[Path, str]:
    """`mymodel.py:Net` -> (the file, `Net`)."""
    file, sep, name = str(text).rpartition(":")
    if not sep or not name.isidentifier() or not file:
        raise ServiceError(
            f"--model {text!r}: write FILE.py:Name, the file and the class or function in it "
            "(e.g. mymodel.py:Net)", error_id="E-ARGS-INVALID")  # fmt: skip
    path = Path(file)
    if base is not None and not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise ServiceError(
            f"{file}: file not found (looked for {path}). Give the path of your network's file "
            "relative to the workspace, as FILE.py:Name", error_id="E-NOT-FOUND")  # fmt: skip
    return path, name


def parse_model_args(items: list[str] | None, names: list[str]) -> dict[str, dict]:
    """`width=64` (every model) or `Net:width=64` (the model called Net) -> {name: {key: value}}."""
    out: dict[str, dict] = {n: {} for n in names}
    for item in items or []:
        key, eq, raw = item.partition("=")
        if not eq or not key.strip():
            raise ServiceError(
                f"--model-arg {item!r}: write key=value (e.g. width=64) or Name:key=value",
                error_id="E-ARGS-INVALID")  # fmt: skip
        who, colon, key = key.rpartition(":")
        if colon and who not in out:
            raise ServiceError(
                f"--model-arg {item!r}: no --model is called {who!r} (they are {names})",
                error_id="E-ARGS-INVALID")  # fmt: skip
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        for n in [who] if colon else names:
            out[n][key.strip()] = value
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refresh_support(dst: Path) -> None:
    """The current core.py (the one Trainer of every network), mlflow_log.py and the measurement script."""
    shutil.copy2(HERE / "core.py", dst / "core.py")
    shutil.copy2(HERE / "mlflow_log.py", dst / "mlflow_log.py")
    shutil.copy2(HERE / "benchmark_measure.py", dst / "bench_measure.py")


def make_baseline_package(src: Path, dst: Path) -> None:
    """A copy of a package of the run, with the current core.py: every network trains with the same Trainer."""
    shutil.copytree(src, dst, ignore=SKIP)
    _refresh_support(dst)
    manifest.seal(dst)


def make_package(src: Path, dst: Path, file: Path, name: str, args: dict, label: str) -> dict:
    """The package of the user's network: the data recipe of `src`, the model of `file:name`."""
    shutil.copytree(src, dst, ignore=SKIP)
    _refresh_support(dst)
    shutil.copy2(file, dst / "user_model.py")
    shutil.copy2(HERE / "benchmark_wrapper.py", dst / "model.py")
    cfg = json.loads((dst / "config.yaml").read_text(encoding="utf-8"))
    user = {
        "file": file.name,
        "callable": name,
        "args": args,
        "sha256": sha256(file),
        "label": label,
    }
    arch = {
        k: v
        for k, v in cfg["arch"].items()
        if k not in ("spec", "params", "flops", "study", "origin")
    }
    cfg["arch"] = {**arch, "family": f"user_{name}", "user": user}
    (dst / "config.yaml").write_text(jsonsafe.dumps(cfg, indent=2), encoding="utf-8")
    manifest.seal(dst)
    return user


def _argv_flags(hp: dict) -> list[str]:
    out: list[str] = []
    for k, v in hp.items():
        if k in FLAGS and v not in (None, ""):
            out += [FLAGS[k], str(v)]
    return out


def _run(
    argv: list[str], cwd: Path, env: dict | None, timeout: float
) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False,
        env={**os.environ, **(env or {})},
    )  # fmt: skip


def _marker(text: str, marker: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith(marker + " "):
            return json.loads(line[len(marker) + 1 :])
    return None


def _tail(text: str, n: int = 12) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def preflight(pkg: Path, data: Path, hp: dict, timeout: float = 900) -> dict:
    """One forward and backward pass of the package on a real batch, in a throwaway copy, with the
    data flags `hp` (target, cube-key, gt...). Raises ServiceError naming what to change."""
    with tempfile.TemporaryDirectory(prefix="dlnet-preflight-") as tmp:
        work = Path(tmp) / "pkg"
        shutil.copytree(pkg, work, ignore=IGNORE)
        argv = [*service.package_python(), str(work / "train.py"), "--data", str(data),
                *_argv_flags({**hp, "epochs": 1, "seed": 0})]  # fmt: skip
        try:
            p = _run(argv, work, {"DLNET_PREFLIGHT": "1"}, timeout)
        except subprocess.TimeoutExpired as e:
            raise ServiceError(
                f"the preflight of {pkg.name} did not finish in {timeout:.0f} s (the data load or your "
                "network's first batch hangs)", error_id="E-NETWORK-REFUSED") from e  # fmt: skip
    res = _marker(p.stdout, "DLNET_PREFLIGHT")
    if res is not None and res["ok"]:
        return res
    if res is not None:
        raise ServiceError(
            f"{pkg.name}: {res['message']}\n  (batch shape {res.get('batch_shape')})",
            error_id="E-NETWORK-REFUSED",
        )
    own = re.search(
        r"UserError: (.*)\Z", p.stderr, re.DOTALL
    )  # the wrapper's own message, already says what to change
    if own:
        raise ServiceError(f"{pkg.name}: {own.group(1).strip()}", error_id="E-NETWORK-REFUSED")
    why = _tail(p.stderr) or _tail(p.stdout)
    raise ServiceError(
        f"{pkg.name}: the network could not be built or the data not loaded before the first "
        f"batch:\n{why}", error_id="E-NETWORK-REFUSED")  # fmt: skip


def measure(pkg: Path, timeout: float = 600) -> dict:
    """`{params, flops, shape}` of the network of a package (`benchmark_measure.py`)."""
    p = _run([*service.package_python(), str(pkg / "bench_measure.py")], pkg, None, timeout)
    res = _marker(p.stdout, "DLNET_MEASURE")
    if res is None:
        raise ServiceError(
            f"{pkg.name}: parameters and FLOPs could not be measured:\n{_tail(p.stderr)}",
            error_id="E-NETWORK-REFUSED")  # fmt: skip
    return res
