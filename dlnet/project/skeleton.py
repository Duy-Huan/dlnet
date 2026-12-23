"""File contents of a generated research project (`dlnet project new`).

`__PKG__` is the import name, `__NAME__` the project name; `files()` fills both in. The generated
code needs numpy, PyYAML and torch, never DLNet.
"""

from __future__ import annotations

PYPROJECT = """[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "__PKG__"
version = "0.1.0"
description = "__NAME__: a long-running research project"
requires-python = ">=3.10"
dependencies = ["numpy", "pyyaml", "torch"]

[project.optional-dependencies]
dev = ["pytest>=8"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--strict-markers"
"""

INIT = '''"""__NAME__."""

__version__ = "0.1.0"
'''

DATA = '''"""Data access: arrays from `data/` and the fixed split from `splits/splits.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def synthetic(n: int, features: int, classes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian blobs: a stand-in that lets a fresh project train end to end."""
    rng = np.random.RandomState(seed)
    centers = rng.normal(0.0, 2.0, size=(classes, features))
    y = rng.randint(0, classes, size=n)
    x = centers[y] + rng.normal(0.0, 1.0, size=(n, features))
    return x.astype("float32"), y.astype("int64")


def load_arrays(root: Path | str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """`X, y` from `data/<file>` (`data.source: file`) or the synthetic stand-in."""
    d = cfg["data"]
    if d.get("source", "synthetic") == "synthetic":
        return synthetic(d["n"], d["features"], d["classes"], cfg["seed"])
    path = Path(root) / d["dir"] / d["file"]
    with np.load(path) as z:
        return z["X"].astype("float32"), z["y"].astype("int64")


def read_splits(root: Path | str, cfg: dict[str, Any]) -> dict[str, Any]:
    """The split file named by `data.splits` (committed; never edited by an experiment)."""
    path = Path(root) / cfg["data"]["splits"]
    return dict(json.loads(path.read_text(encoding="utf-8")))


def split_indices(n: int, spec: dict[str, Any]) -> dict[str, np.ndarray]:
    """`train`, `val`, `test` index arrays: stored `indices`, else a seeded permutation."""
    if spec.get("indices"):
        out = {k: np.asarray(v, dtype="int64") for k, v in spec["indices"].items()}
        if any(len(v) and int(v.max()) >= n for v in out.values()):
            raise ValueError("a stored split index is outside the data")
        return out
    frac = spec["fractions"]
    order = np.random.RandomState(spec["seed"]).permutation(n)
    n_train = int(round(n * frac["train"]))
    n_val = int(round(n * frac["val"]))
    return {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }
'''

MODELS_INIT = '''"""Models: add a file per architecture and register it here."""

from __future__ import annotations

from typing import Any

from torch import nn

from .mlp import MLP

REGISTRY: dict[str, type[nn.Module]] = {"mlp": MLP}


def build_model(cfg: dict[str, Any], in_dim: int, out_dim: int) -> nn.Module:
    """The model named by `model.name`, built from the `model` section of the config."""
    section = dict(cfg["model"])
    name = section.pop("name")
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](in_dim, out_dim, **section)
'''

MLP = '''"""A small multilayer perceptron: the starting baseline."""

from __future__ import annotations

from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = in_dim
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # type: ignore[no-untyped-def]
        return self.net(x)
'''

LOSSES = '''"""Loss functions by name (`train.loss` in the config)."""

from __future__ import annotations

from torch import nn

LOSSES = {"cross_entropy": nn.CrossEntropyLoss, "mse": nn.MSELoss}


def build_loss(name: str) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"unknown loss {name!r}; known: {', '.join(sorted(LOSSES))}")
    return LOSSES[name]()
'''

METRICS = '''"""Metrics: plain functions of tensors."""

from __future__ import annotations

import torch


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of rows whose arg-max class is the label."""
    return float((logits.argmax(dim=1) == y).float().mean().item())
'''

LIB_INIT = '''"""Helpers copied from DLNet by `dlnet project new`: the experiment log, the data manifest and
the run record. Standard library plus PyYAML; the project does not need DLNet installed."""
'''

TRAINING = '''"""Train and evaluate one experiment; `scripts/train.py` and `scripts/eval.py` call these."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_arrays, read_splits, split_indices
from .lib import runinfo
from .losses import build_loss
from .metrics import accuracy
from .models import build_model


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _prepare(root: Path, cfg: dict[str, Any]):  # type: ignore[no-untyped-def]
    x, y = load_arrays(root, cfg)
    idx = split_indices(len(y), read_splits(root, cfg))
    mean = x[idx["train"]].mean(axis=0)
    std = x[idx["train"]].std(axis=0) + 1e-6  # statistics of the training rows only
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(y)
    return xt, yt, idx


def train(root: Path | str, exp_id: str, *, allow_dirty: bool = False) -> dict[str, Any]:
    """Train `exp_id` on the train split, score `val_acc` per epoch, record the run in the log."""
    root = Path(root)
    cfg = runinfo.load_config(root, exp_id)
    state = runinfo.git_state(root)
    if state["dirty"] and not allow_dirty:
        raise RuntimeError(
            "the working tree has uncommitted changes (or this is not a git repository): "
            "commit first, or pass --allow-dirty for a scratch run that the log marks +dirty"
        )
    _seed(int(cfg["seed"]))
    xt, yt, idx = _prepare(root, cfg)
    t = cfg["train"]
    model = build_model(cfg, xt.shape[1], int(yt.max()) + 1)
    loss_fn = build_loss(t["loss"])
    opt = torch.optim.Adam(model.parameters(), lr=float(t["lr"]))
    tr = torch.from_numpy(idx["train"])
    va = torch.from_numpy(idx["val"])
    run_dir = root / "runs" / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    runinfo.explog.update_row(root / runinfo.LOG, exp_id, status="running")
    val_acc = 0.0
    with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as log:
        for epoch in range(1, int(t["epochs"]) + 1):
            model.train()
            order = tr[torch.randperm(len(tr))]
            total = 0.0
            for start in range(0, len(order), int(t["batch_size"])):
                b = order[start : start + int(t["batch_size"])]
                opt.zero_grad()
                loss = loss_fn(model(xt[b]), yt[b])
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(b)
            model.eval()
            with torch.no_grad():
                val_acc = accuracy(model(xt[va]), yt[va])
            row = {"epoch": epoch, "train_loss": total / len(tr), "val_acc": val_acc}
            log.write(json.dumps(row) + "\\n")
    torch.save({"state": model.state_dict(), "in_dim": xt.shape[1], "out_dim": int(yt.max()) + 1},
               run_dir / "model.pt")
    return runinfo.finish_run(root, exp_id, cfg=cfg, state=state, metrics={"val_acc": val_acc})


def evaluate(root: Path | str, exp_id: str) -> dict[str, Any]:
    """Score the trained model of `exp_id` on the test split (look at it once, at the end)."""
    root = Path(root)
    cfg = runinfo.load_config(root, exp_id)
    ckpt = root / "runs" / exp_id / "model.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"{exp_id} has no trained model: run scripts/train.py {exp_id}")
    _seed(int(cfg["seed"]))
    xt, yt, idx = _prepare(root, cfg)
    saved = torch.load(ckpt, weights_only=True)
    model = build_model(cfg, saved["in_dim"], saved["out_dim"])
    model.load_state_dict(saved["state"])
    model.eval()
    te = torch.from_numpy(idx["test"])
    with torch.no_grad():
        test_acc = accuracy(model(xt[te]), yt[te])
    return runinfo.add_metrics(root, exp_id, {"test_acc": test_acc})
'''

FIGURES = '''"""Figures and tables for the paper, rebuilt from `runs/` and `experiments/LOG.md`."""

from __future__ import annotations

import json
from pathlib import Path

from .lib import explog

_COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")


def learning_curves(root: Path | str) -> Path:
    """`paper/figures/learning_curves.svg`: validation accuracy per epoch of every run."""
    root = Path(root)
    curves: dict[str, list[float]] = {}
    for path in sorted((root / "runs").glob("E*/metrics.jsonl")):
        lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln]
        curves[path.parent.name] = [float(r["val_acc"]) for r in lines]
    w, h, pad = 480, 300, 40
    body = []
    for i, (name, ys) in enumerate(curves.items()):
        color = _COLORS[i % len(_COLORS)]
        step = (w - 2 * pad) / max(len(ys) - 1, 1)
        pts = " ".join(f"{pad + k * step:.1f},{h - pad - y * (h - 2 * pad):.1f}" for k, y in enumerate(ys))
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        body.append(f'<text x="{w - pad}" y="{pad + 14 * i}" fill="{color}" font-size="11" '
                    f'text-anchor="end">{name}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
           f'height="{h}"><rect width="{w}" height="{h}" fill="white"/>'
           f'<text x="{pad}" y="20" font-size="12">val_acc per epoch</text>'
           + "".join(body) + "</svg>\\n")
    out = root / "paper" / "figures" / "learning_curves.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def results_table(root: Path | str) -> Path:
    """`paper/tables/results.md`: the log rows that finished."""
    root = Path(root)
    rows = [r for r in explog.read_rows(root / "experiments" / "LOG.md") if r["status"] == "done"]
    lines = ["| ID | hypothesis | commit | result |", "|---|---|---|---|"]
    lines += [f"| {r['ID']} | {r['hypothesis']} | {r['commit']} | {r['result']} |" for r in rows]
    out = root / "paper" / "tables" / "results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    return out
'''

CLI = '''"""Entry points of `scripts/train.py`, `scripts/eval.py` and `scripts/make_figures.py`."""

from __future__ import annotations

import argparse
from pathlib import Path


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve()


def train_main(argv: list[str] | None = None) -> int:
    from .training import train

    ap = argparse.ArgumentParser(prog="train.py", description="Train one experiment.")
    ap.add_argument("exp_id", help="experiment ID, for example E001")
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    ap.add_argument("--allow-dirty", action="store_true", help="scratch run; the log marks it")
    args = ap.parse_args(argv)
    info = train(_root(args), args.exp_id, allow_dirty=args.allow_dirty)
    print(f"{args.exp_id}: {info['metrics']} (commit {info['commit'][:12] or 'none'})")
    return 0


def eval_main(argv: list[str] | None = None) -> int:
    from .training import evaluate

    ap = argparse.ArgumentParser(prog="eval.py", description="Score an experiment on test.")
    ap.add_argument("exp_id", help="experiment ID, for example E001")
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    args = ap.parse_args(argv)
    info = evaluate(_root(args), args.exp_id)
    print(f"{args.exp_id}: {info['metrics']}")
    return 0


def figures_main(argv: list[str] | None = None) -> int:
    from .figures import learning_curves, results_table

    ap = argparse.ArgumentParser(prog="make_figures.py", description="Rebuild paper/ outputs.")
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    args = ap.parse_args(argv)
    for path in (learning_curves(_root(args)), results_table(_root(args))):
        print(path)
    return 0
'''

SCRIPT = '''"""__DOC__"""

from __PKG__.cli import __FUNC__

if __name__ == "__main__":
    raise SystemExit(__FUNC__())
'''

BASE_YAML = """# Defaults of every experiment. configs/exp/E0NN.yaml overrides keys of this file (deep merge).
seed: 1234
data:
  source: synthetic   # set to "file" once data/<file> is listed in data/manifest.json
  dir: data
  file: dataset.npz   # arrays X (n, features) and y (n,)
  splits: splits/splits.json
  n: 600
  features: 8
  classes: 3
model:
  name: mlp
  hidden: 32
  depth: 2
train:
  loss: cross_entropy
  epochs: 5
  batch_size: 32
  lr: 0.001
"""

SPLITS = """{
  "seed": 1234,
  "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
  "indices": null
}
"""

DATA_README = """# Data

Raw data is git-ignored (only this file and `manifest.json` are committed).

1. Put the files here (or fetch them; write down how below).
2. Run `python -m __PKG__.lib.manifest update` to hash them into `manifest.json`, then commit it.
3. `dlnet project check` (or `python -m __PKG__.lib.manifest verify`) compares the files with it.

## Sources

- (describe where each file comes from, its licence and the date you fetched it)
"""

REQUIREMENTS_NOTE = """# Environment recorded when the project was created. Refresh after changing dependencies:
#   pip freeze --exclude-editable > requirements.lock
"""

AGENTS = """# __NAME__

A long-running research project made with DLNet (`dlnet project new`). Read this before editing.

## Layout

- `src/__PKG__/`: code. `data.py`, `models/`, `losses.py`, `metrics.py`, `training.py`; `lib/` holds
  the log, manifest and run helpers copied from DLNet (stdlib + PyYAML; do not edit by hand).
- `configs/base.yaml` and `configs/exp/E0NN.yaml`: one config file per experiment ID.
- `data/` (ignored except `README.md`, `manifest.json`), `splits/` (fixed), `runs/` (ignored).
- `experiments/LOG.md`: one markdown table, columns ID, hypothesis, config, commit, data, result,
  mlflow, status. Keep it machine-readable.
- `scripts/train.py E0NN`, `scripts/eval.py E0NN`, `scripts/make_figures.py`; `tests/`; `paper/`.

## Rules

- One experiment = one ID. Create it with `dlnet project exp new "hypothesis"` and commit its
  config before training; train from a clean commit (`--allow-dirty` only for scratch runs).
- Never change `splits/` or `data/manifest.json` inside an experiment; a new split is a new
  decision and a commit of its own. Statistics come from the training rows only.
- Look at the test split once, with `scripts/eval.py`, after the model is fixed.
- A number in the paper must trace to a log row: ID, commit, data hash.
- Run `dlnet project check` and `python -m pytest -q` before committing.
- Project memory lives in `.agents/memory.md`: add decisions and dead ends there.
"""

CLAUDE = "@AGENTS.md\n"

MEMORY = """# Project memory: __NAME__

- Created with DLNet __VERSION__ (`dlnet project new`).
- Decisions, dead ends and open questions go here, newest first.
"""

LOG_FILE = "experiments/LOG.md"

TESTS_DATA = """from __future__ import annotations

import numpy as np
import pytest

from __PKG__.data import split_indices, synthetic


def test_synthetic_shapes_and_determinism():
    x, y = synthetic(50, 4, 3, seed=1)
    x2, _ = synthetic(50, 4, 3, seed=1)
    assert x.shape == (50, 4) and y.shape == (50,)
    assert np.array_equal(x, x2)


def test_split_is_a_partition():
    spec = {"seed": 3, "fractions": {"train": 0.6, "val": 0.2, "test": 0.2}, "indices": None}
    parts = split_indices(100, spec)
    joined = np.concatenate([parts["train"], parts["val"], parts["test"]])
    assert sorted(joined.tolist()) == list(range(100))
    assert len(parts["train"]) == 60


def test_stored_indices_win_and_are_range_checked():
    spec = {"seed": 0, "fractions": {}, "indices": {"train": [0, 1], "val": [2], "test": [3]}}
    assert split_indices(4, spec)["val"].tolist() == [2]
    with pytest.raises(ValueError):
        split_indices(3, spec)
"""

TESTS_MODELS = """from __future__ import annotations

import pytest
import torch

from __PKG__.losses import build_loss
from __PKG__.metrics import accuracy
from __PKG__.models import build_model


def test_forward_backward_shape():
    cfg = {"model": {"name": "mlp", "hidden": 8, "depth": 2}}
    model = build_model(cfg, 5, 3)
    out = model(torch.randn(4, 5))
    assert out.shape == (4, 3)
    build_loss("cross_entropy")(out, torch.tensor([0, 1, 2, 0])).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        build_model({"model": {"name": "nope"}}, 2, 2)
    with pytest.raises(ValueError):
        build_loss("nope")


def test_accuracy():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    assert accuracy(logits, torch.tensor([0, 1, 1])) == pytest.approx(2 / 3)
"""

TESTS_PROJECT = '''"""Checks of the project itself: the log parses, the data matches its manifest, splits are set."""

from __future__ import annotations

import json
from pathlib import Path

from __PKG__.lib import explog, manifest, runinfo

ROOT = Path(__file__).resolve().parent.parent


def test_the_log_parses_and_ids_are_unique():
    rows = explog.read_rows(ROOT / "experiments" / "LOG.md")
    ids = [r["ID"] for r in rows]
    assert len(ids) == len(set(ids))
    for row in rows:
        assert (ROOT / row["config"]).is_file()


def test_data_matches_the_manifest():
    assert manifest.verify(ROOT) == []


def test_splits_are_fixed():
    spec = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    assert isinstance(spec["seed"], int)
    assert abs(sum(spec["fractions"].values()) - 1.0) < 1e-9


def test_base_config_loads():
    cfg = runinfo.deep_merge(
        {"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}
    )
    assert cfg == {"a": {"x": 1, "y": 3}}
'''

TESTS_SMOKE = '''"""A short train + eval + figures run in a scratch copy of the project."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from __PKG__.cli import eval_main, figures_main, train_main
from __PKG__.lib import explog, runinfo

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def scratch(tmp_path):
    for rel in ("configs", "splits"):
        shutil.copytree(ROOT / rel, tmp_path / rel)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "manifest.json").write_text('{"version": 1, "files": {}}\\n')
    (tmp_path / "experiments").mkdir()
    explog.new_log(tmp_path / "experiments" / "LOG.md")
    cfg = tmp_path / "configs" / "exp" / "E001.yaml"
    cfg.write_text('id: E001\\nhypothesis: "smoke"\\ntrain:\\n  epochs: 2\\n', encoding="utf-8")
    explog.append_row(
        tmp_path / "experiments" / "LOG.md",
        {"ID": "E001", "hypothesis": "smoke", "config": "configs/exp/E001.yaml", "status": "planned"},
    )
    return tmp_path


def test_a_dirty_tree_is_refused_unless_allowed(scratch):
    with pytest.raises(RuntimeError, match="uncommitted"):
        train_main(["E001", "--root", str(scratch)])


def test_train_eval_and_figures(scratch):
    assert train_main(["E001", "--root", str(scratch), "--allow-dirty"]) == 0
    assert eval_main(["E001", "--root", str(scratch)]) == 0
    row = explog.read_rows(scratch / "experiments" / "LOG.md")[0]
    assert row["status"] == "done" and row["commit"].endswith("+dirty")
    assert "val_acc=" in row["result"] and "test_acc=" in row["result"]
    assert runinfo.git_state(scratch)["dirty"] is True
    assert figures_main(["--root", str(scratch)]) == 0
    assert (scratch / "paper" / "figures" / "learning_curves.svg").is_file()
    assert "E001" in (scratch / "paper" / "tables" / "results.md").read_text()


def test_eval_needs_a_trained_model(scratch):
    with pytest.raises(FileNotFoundError):
        eval_main(["E001", "--root", str(scratch)])
'''

GITIGNORE_EXTRA = (
    ".dlnet/worktrees/",
    "data/*",
    "!data/README.md",
    "!data/manifest.json",
    "*.egg-info/",
    ".ipynb_checkpoints/",
    ".pytest_cache/",
    ".venv/",
    "*.pt",
    "*.pth",
    "*.ckpt",
)

SCRIPTS = {
    "train.py": ("Train one experiment: python scripts/train.py E001", "train_main"),
    "eval.py": ("Score a trained experiment on the test split.", "eval_main"),
    "make_figures.py": ("Rebuild paper/figures and paper/tables.", "figures_main"),
}

GITKEEP_DIRS = ("configs/exp", "notebooks", "paper/figures", "paper/tables", "tests")


def files(pkg: str, name: str, version: str) -> dict[str, str]:
    """Relative path -> content of every text file of a new project (no `lib/` copies, no lock)."""

    def fill(text: str) -> str:
        return (
            text.replace("__PKG__", pkg).replace("__NAME__", name).replace("__VERSION__", version)
        )

    src = f"src/{pkg}"
    out = {
        "pyproject.toml": PYPROJECT,
        f"{src}/__init__.py": INIT,
        f"{src}/data.py": DATA,
        f"{src}/models/__init__.py": MODELS_INIT,
        f"{src}/models/mlp.py": MLP,
        f"{src}/losses.py": LOSSES,
        f"{src}/metrics.py": METRICS,
        f"{src}/lib/__init__.py": LIB_INIT,
        f"{src}/training.py": TRAINING,
        f"{src}/figures.py": FIGURES,
        f"{src}/cli.py": CLI,
        "configs/base.yaml": BASE_YAML,
        "splits/splits.json": SPLITS,
        "data/README.md": DATA_README,
        "data/manifest.json": '{\n  "files": {},\n  "version": 1\n}\n',
        "AGENTS.md": AGENTS,
        ".agents/memory.md": MEMORY,
        "tests/test_data.py": TESTS_DATA,
        "tests/test_models.py": TESTS_MODELS,
        "tests/test_project.py": TESTS_PROJECT,
        "tests/test_smoke.py": TESTS_SMOKE,
    }
    for fname, (doc, func) in SCRIPTS.items():
        out[f"scripts/{fname}"] = SCRIPT.replace("__DOC__", doc).replace("__FUNC__", func)
    return {path: fill(text) for path, text in out.items()}
