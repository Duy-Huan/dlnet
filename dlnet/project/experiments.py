"""`dlnet project exp new "hypothesis"`: the next experiment ID, its config file, its log row."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import explog
from .runinfo import LOG

CONFIG_DIR = "configs/exp"


def log_path(root: Path | str) -> Path:
    """`experiments/LOG.md` of the project at `root`; `ValueError` when it is not a research project."""
    path = Path(root) / LOG
    if not path.is_file():
        raise ValueError(f"{root} is not a research project: {LOG} is missing (dlnet project new)")
    return path


def new_experiment(
    root: Path | str, hypothesis: str, *, lab: str | None = None, exp_id: str | None = None
) -> dict[str, Any]:
    """Create `configs/exp/E0NN.yaml` and a `planned` row; nothing is trained or committed.

    `exp_id` (`E012`) names the experiment instead of the next free number; `dlnet exp start` uses it
    because the ID is chosen before the worktree exists."""
    text = " ".join(hypothesis.split())
    if not text:
        raise ValueError("the hypothesis is empty: say what you expect and why")
    log = log_path(root)
    if exp_id is None:
        exp_id = explog.next_id(explog.read_rows(log))
    elif not explog.ID_RE.match(exp_id):
        raise ValueError(f"bad experiment ID {exp_id!r}; expected E001, E002, ...")
    rel = f"{CONFIG_DIR}/{exp_id}.yaml"
    config = Path(root) / rel
    if config.exists():
        raise ValueError(f"{rel} exists but {exp_id} is not in the log: remove it or add the row")
    lines = [f"id: {exp_id}", f"hypothesis: {json.dumps(text)}"]
    if lab:
        lines.append(f"lab: {json.dumps(lab)}")
    lines.append("# Keys below override configs/base.yaml (deep merge). Commit before training.")
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    explog.append_row(
        log,
        {"ID": exp_id, "hypothesis": text, "config": rel, "status": "planned"},
    )
    return {"id": exp_id, "config": rel, "hypothesis": text, "status": "planned"}
