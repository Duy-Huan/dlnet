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
import sys
import tempfile
from pathlib import Path

from . import jsonsafe, manifest, service, sr_start
from .service import ServiceError
from .trials import FLAGS, IGNORE

HERE = Path(__file__).resolve().parent
KINDS = ("tabular", "image", "hsi", "series", "hsi-sr")
SKIP = shutil.ignore_patterns(
    "model.pt", "preprocess.json", "predictions.*", "__pycache__", "*.pyc", "tests", "model.pt2",
    "architecture.svg", "report.md",
    # what a sweep promoted is the default of every trial of a package: a benchmark trains with the
    # weight decay and batch size its table prints, those of the design (or --wd / --batch)
    "best_hparams.json",
)  # fmt: skip

INTERFACE = """\
Your file is plain PyTorch. No base class, no `import dlnet`.

    FILE.py:Name     Name is a class (an nn.Module) or a function that returns an nn.Module.
    Name(in_dim, out_dim)   the first two positional arguments; or keyword arguments, by name:
                     in_dim, out_dim, input_shape (the shape of ONE sample, a tuple), scale and any
                     other argument you declare and give with --model-arg key=value.
    forward(x)       x is the batch the data plugin builds, the same for every network:
                       tabular   (batch, features)            in_dim = features
                       image     (batch, channels, H, W)      in_dim = channels
                       series    (batch, channels, time)      in_dim = channels
                       hsi       (batch, bands, patch, patch) in_dim = bands (after PCA)
                       hsi-sr    (batch, bands, h, w)         in_dim = bands, the low-resolution tile
                     Return ONE tensor of raw scores: (batch, out_dim). No softmax at the end:
                     training applies cross-entropy to the scores itself. Regression: out_dim is 1.
                     Super-resolution: the high-resolution tile (batch, out_dim, h * scale, w * scale);
                     declare `scale` and DLNet passes the factor of the data; declare `base=None` and it
                     passes a module: base(x) is the image to start from, of the size of the output (bicubic
                     interpolation, or iterative back-projection with --sr-base back-projection). With `--task fusion` the
                     input is [upsampled cube | multispectral image] at the high-resolution size.
    Several files   `import blocks` / `from layers.attn import X` next to your file (also a package with
                     relative imports) are found with ast and copied with it; their sha256 decides
                     "your file changed". A local module named like core, model, train or a standard
                     library module, or an import that leaves the folder, is refused with what to rename.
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
    "hsi-sr": '''\
import torch
from torch import nn
from torch.nn import functional as F


class Net(nn.Module):
    """x: (batch, bands, h, w) -> (batch, bands, h * scale, w * scale).

    A few convolutions predict what the image `base(x)` misses; the last layer starts at zero, so training
    starts from that image. DLNet passes `base`: bicubic interpolation, or back-projection with
    `--sr-base back-projection`. Without it the network interpolates by itself."""

    def __init__(self, in_dim, out_dim, scale=4, width=64, base=None):
        super().__init__()
        self.scale, self.base = scale, base
        self.body = nn.Sequential(
            nn.Conv2d(in_dim, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, out_dim * scale**2, 3, padding=1), nn.PixelShuffle(scale),
        )
        nn.init.zeros_(self.body[-2].weight)
        nn.init.zeros_(self.body[-2].bias)

    def forward(self, x):
        if self.base is not None:
            return self.base(x) + self.body(x)
        up = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return up + self.body(x)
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
    """The current core.py (the one Trainer of every network), view_keep.py, mlflow_log.py and the measurement script."""
    shutil.copy2(HERE / "core.py", dst / "core.py")
    shutil.copy2(HERE / "view_keep.py", dst / "view_keep.py")
    shutil.copy2(HERE / "mlflow_log.py", dst / "mlflow_log.py")
    shutil.copy2(HERE / "benchmark_measure.py", dst / "bench_measure.py")


def _copy(src: Path, dst: Path) -> None:
    """The package `src` in `dst` with the current Trainer; what was copied is what was exported."""
    shutil.copytree(src, dst, ignore=SKIP)
    if (dst / manifest.NAME).exists():
        manifest.verify(dst)
    _refresh_support(dst)


def make_baseline_package(src: Path, dst: Path, base: dict | None = None) -> None:
    """A copy of a package of the run, with the current core.py: every network trains with the same Trainer.
    `base`: the start of a super-resolution network, instead of its own ({}: bicubic; None: its own)."""
    _copy(src, dst)
    cfg = json.loads((dst / "config.yaml").read_text(encoding="utf-8"))
    arch = cfg.get("arch") or {}
    ours = arch.get("spec") and str(arch.get("head")).startswith("sr")
    if base is not None and ours and (arch.get("base") or {}) != base:
        from . import export, plugins

        cfg["arch"] = _started(arch, base)
        (dst / "config.yaml").write_text(jsonsafe.dumps(cfg, indent=2), encoding="utf-8")
        export.write_model(dst, 1, cfg["arch"], plugins.get_plugin(cfg["plugin"]), cfg["out_dim"])
    manifest.seal(dst)


def _started(arch: dict, base: dict) -> dict:
    return {**{k: v for k, v in arch.items() if k != "base"}, **({"base": base} if base else {})}


OTHER_PACKAGES = frozenset(
    {"torch", "torchvision", "torchaudio", "numpy", "scipy", "sklearn", "pandas", "einops"}
)


def reserved_names(pkg: Path) -> set[str]:
    """Top-level module names a local file of yours must not take: the files of the package it joins
    (core, model, train, ...), the names this benchmark adds, the standard library and torch."""
    own = {p.stem for p in pkg.glob("*.py")} | {p.name for p in pkg.iterdir() if p.is_dir()}
    return (
        own
        | {"user_model", "model", "bench_measure", "sr_base", "view_keep"}
        | OTHER_PACKAGES
        | set(sys.stdlib_module_names)
    )


def digest(files: dict[str, Path]) -> str:
    """One sha256 over the names and contents of every file of a network (what 'your file changed' means)."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}:{sha256(files[rel])}\n".encode())
    return h.hexdigest()


def _refuse(text: str) -> ServiceError:
    return ServiceError(text, error_id="E-NETWORK-REFUSED")


def _module_file(base: Path, parts: list[str]) -> Path | None:
    """The file `base/a/b/c.py` or `base/a/b/c/__init__.py` of the module a.b.c, if it exists."""
    target = base.joinpath(*parts)
    for cand in (target.with_name(target.name + ".py"), target / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def local_files(file: Path, reserved: set[str] | None = None) -> dict[str, Path]:
    """`{path relative to the folder of the model file: file}` of the model file and of every file next
    to it that it imports, found with `ast` (nothing is imported or run here), recursively: `import
    blocks`, `from layers.attn import X`, and relative imports inside such a package. Everything else
    (torch, einops, an installed package) is left alone. Refused with what to change: a local module
    named like a file of the package or of the standard library, an import that leaves the folder, a
    relative import in the model file itself."""
    root = file.parent.resolve()
    found: dict[str, Path] = {}
    todo = [file.resolve()]

    def inside(path: Path) -> str:
        real = path.resolve()
        if root != real and root not in real.parents:
            raise _refuse(f"{path} is outside the folder of {file.name} ({root}): a network is copied "
                          "with the files next to it only. Move that code into the folder, or install it as a package")  # fmt: skip
        return real.relative_to(root).as_posix()

    def add(path: Path | None, importer: Path) -> None:
        if path is None:
            return
        rel = inside(path)
        top = rel.split("/")[0].removesuffix(".py")
        if reserved and top in reserved and path.resolve() != file.resolve():
            raise _refuse(f"{rel} (imported by {importer.name}) has the name of a module that DLNet or "
                          f"Python already uses ({top}): rename it, e.g. to my_{top}")  # fmt: skip
        if rel in found:
            return
        found[rel] = path.resolve()
        todo.append(path.resolve())
        parent = path.resolve().parent
        while parent != root and root in parent.parents:  # the __init__.py of the packages above it
            init = parent / "__init__.py"
            if init.is_file():
                add(init, importer)
            parent = parent.parent

    found[file.name] = file.resolve()
    while todo:
        cur = todo.pop()
        try:
            tree = ast.parse(cur.read_bytes(), str(cur))  # bytes: BOM and coding line
        except SyntaxError as e:
            raise _refuse(f"{cur.name} has a syntax error at line {e.lineno}: {e.msg}") from e
        for node in ast.walk(tree):
            names: list[tuple[Path, list[str]]] = []
            if isinstance(node, ast.Import):
                names = [(root, a.name.split(".")) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if cur == file.resolve():
                        raise _refuse(f"{file.name} line {node.lineno}: a relative import in the model file "
                                      "itself cannot work (it is loaded as one file): write `from blocks import X`")  # fmt: skip
                    base = cur.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    inside(base)
                else:
                    base = root
                mod = node.module.split(".") if node.module else []
                names = [(base, mod)] + [
                    (base, [*mod, a.name]) for a in node.names if a.name != "*"
                ]
            for base, parts in names:
                if parts:
                    add(_module_file(base, parts), cur)
    return found


def make_package(src: Path, dst: Path, file: Path, name: str, args: dict, label: str,
                 files: dict[str, Path] | None = None, base: dict | None = None) -> dict:  # fmt: skip
    """The package of the user's network: the data recipe of `src`, the model of `file:name` and the
    files next to it that it imports (`files`, from `local_files`). `base`: the image a super-resolution
    network can start from ({}: bicubic; None: that of `src`)."""
    files = files or local_files(file, reserved_names(src))
    _copy(src, dst)
    shutil.copy2(HERE / "benchmark_wrapper.py", dst / "model.py")
    for rel, path in files.items():
        target = dst / ("user_model.py" if rel == file.name else rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cfg = json.loads((dst / "config.yaml").read_text(encoding="utf-8"))
    user = {
        "file": file.name,
        "callable": name,
        "args": args,
        "sha256": digest(files),
        "files": {rel: sha256(path) for rel, path in sorted(files.items())},
        "label": label,
    }
    arch = {
        k: v
        for k, v in cfg["arch"].items()
        if k not in ("spec", "params", "flops", "study", "origin")
    }
    arch = arch if base is None else _started(arch, base)
    cfg["arch"] = {**arch, "family": f"user_{name}", "user": user}
    if sr_start.enlarges(cfg):
        from . import standalone

        (dst / "sr_base.py").write_text(standalone.start_source(), encoding="utf-8")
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
        argv, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=timeout, check=False,
        env={**os.environ, **(env or {})},
    )  # fmt: skip


def _marker(text: str, marker: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith(marker + " "):
            return json.loads(line[len(marker) + 1 :])
    return None


def _tail(text: str, n: int = 12) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def preflight(
    pkg: Path, data: Path, hp: dict, timeout: float = 900, name: str | None = None,
    timed: bool = False,
) -> dict:  # fmt: skip
    """One forward and backward pass of the package on a real batch, in a throwaway copy, with the
    data flags `hp` (target, cube-key, gt...). Raises ServiceError naming what to change in the
    network `name`. `timed`: also `steps`, `step_s`, `eval_s` and `start_s` (`benchmark_step_time.py`)."""
    name = name or pkg.name
    with tempfile.TemporaryDirectory(prefix="dlnet-preflight-") as tmp:
        work = Path(tmp) / "pkg"
        shutil.copytree(pkg, work, ignore=IGNORE)
        script = "train.py"
        if timed:
            script = "step_time.py"
            shutil.copy2(HERE / "benchmark_step_time.py", work / script)
        argv = [*service.package_python(), str(work / script), "--data", str(data),
                *_argv_flags({**hp, "epochs": 1, "seed": 0})]  # fmt: skip
        try:
            p = _run(argv, work, {"DLNET_PREFLIGHT": "1"}, timeout)
        except subprocess.TimeoutExpired as e:
            raise ServiceError(
                f"the preflight of {name} did not finish in {timeout:.0f} s (the data load or your "
                "network's first batch hangs)", error_id="E-NETWORK-REFUSED") from e  # fmt: skip
    res = _marker(p.stdout, "DLNET_PREFLIGHT")
    if res is not None and res["ok"] and p.returncode == 0:
        return {**res, **(_marker(p.stdout, "DLNET_STEP") or {})}
    if res is not None and res["ok"]:  # one real step or the validation pass failed
        raise ServiceError(f"{name}: the first training step failed:\n{_tail(p.stderr)}",
                           error_id="E-NETWORK-REFUSED")  # fmt: skip
    if res is not None:
        raise ServiceError(
            f"{name}: {res['message']}\n  (batch shape {res.get('batch_shape')})",
            error_id="E-NETWORK-REFUSED",
        )
    own = re.search(
        r"UserError: (.*)\Z", p.stderr, re.DOTALL
    )  # the wrapper's own message, already says what to change
    if own:
        raise ServiceError(f"{name}: {own.group(1).strip()}", error_id="E-NETWORK-REFUSED")
    why = _tail(p.stderr) or _tail(p.stdout)
    raise ServiceError(
        f"{name}: the network could not be built or the data not loaded before the first "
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
