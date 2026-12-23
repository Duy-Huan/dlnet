"""What a run records: git state, merged config, `runs/<ID>/run.json` and its row in the log.

Standard library plus PyYAML (imported when a config is read); copied into generated projects as
`lib/runinfo.py`. A run from a dirty tree is allowed only on request and is marked `+dirty`.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from . import explog, manifest

LOG = "experiments/LOG.md"
OUTPUTS = (LOG, "paper/")  # written by runs, so they do not make the tree "dirty"


def _git(root: Path, *args: str) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


def git_state(root: Path | str) -> dict[str, Any]:
    """`{git, commit, dirty}`; outside a repository (or before a first commit) `dirty` is true."""
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    if head is None or status is None:
        return {"git": False, "commit": "", "dirty": True}
    prefix = (_git(root, "rev-parse", "--show-prefix") or "").strip()
    outputs = tuple(prefix + o for o in OUTPUTS)
    changed = [ln[3:].rsplit(" -> ", 1)[-1] for ln in status.splitlines() if ln]
    dirty = any(not p.startswith(outputs) for p in changed)
    return {"git": True, "commit": head.strip(), "dirty": dirty}


_EXP_BRANCH = re.compile(r"^dlnet/exp/(E\d{3,})-")


def run_context(root: Path | str) -> dict[str, str]:
    """`{exp, branch}` of the checkout at `root`: the branch (empty on a detached HEAD or outside
    git) and, in an experiment worktree (`dlnet/exp/E012-...`), its ID."""
    branch = (_git(Path(root), "symbolic-ref", "--short", "-q", "HEAD") or "").strip()
    found = _EXP_BRANCH.match(branch)
    return {"exp": found.group(1) if found else "", "branch": branch}


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`base` with `over` laid on top; nested dicts are merged, anything else is replaced."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(root: Path | str, exp_id: str) -> dict[str, Any]:
    """`configs/base.yaml` with `configs/exp/<exp_id>.yaml` on top (and `id` set)."""
    import yaml

    root = Path(root)
    if not explog.ID_RE.match(exp_id):
        raise ValueError(f"bad experiment ID {exp_id!r}; expected E001, E002, ...")
    path = root / "configs" / "exp" / f"{exp_id}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no config for {exp_id}: {path}")
    base = yaml.safe_load((root / "configs" / "base.yaml").read_text(encoding="utf-8")) or {}
    exp = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = deep_merge(base, exp)
    cfg["id"] = exp_id
    return cfg


def config_digest(cfg: dict[str, Any]) -> str:
    """sha256 of the merged config, key order ignored."""
    text = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_result(metrics: dict[str, Any]) -> str:
    """`name=value; name=value` for the `result` cell (`-` when empty)."""
    parts = [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()]
    return "; ".join(parts) or explog.EMPTY


def _commit_cell(state: dict[str, Any]) -> str:
    return (state["commit"][:12] or "none") + ("+dirty" if state["dirty"] else "")


def split_digest(root: Path | str, cfg: dict[str, Any]) -> str:
    """sha256 of the split file the config names (`data.splits`), `""` when there is none."""
    name = (cfg.get("data") or {}).get("splits") if isinstance(cfg.get("data"), dict) else None
    path = Path(root) / str(name) if name else None
    if path is None or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finish_run(
    root: Path | str,
    exp_id: str,
    *,
    cfg: dict[str, Any],
    state: dict[str, Any],
    metrics: dict[str, Any],
    status: str = "done",
    mlflow: str = explog.EMPTY,
) -> dict[str, Any]:
    """Write `runs/<exp_id>/run.json` and fill the log row (commit, data, result, status)."""
    root = Path(root)
    data = manifest.digest(root)
    info = {
        "id": exp_id,
        "commit": state["commit"],
        "dirty": state["dirty"],
        **run_context(root),
        "seed": cfg.get("seed"),
        "epochs": (cfg.get("train") or {}).get("epochs")
        if isinstance(cfg.get("train"), dict)
        else None,
        "split_sha256": split_digest(root, cfg),
        "config_sha256": config_digest(cfg),
        "data": data,
        "metrics": metrics,
        "status": status,
    }
    run_dir = root / "runs" / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    explog.update_row(
        root / LOG,
        exp_id,
        commit=_commit_cell(state),
        data=data[:12],
        result=format_result(metrics),
        mlflow=mlflow,
        status=status,
    )
    return info


def add_metrics(root: Path | str, exp_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Merge `metrics` (for example `test_acc` from `eval.py`) into the run and its log row."""
    root = Path(root)
    path = root / "runs" / exp_id / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"{exp_id} has no run yet: {path}")
    info = json.loads(path.read_text(encoding="utf-8"))
    info["metrics"] = {**info["metrics"], **metrics}
    path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    explog.update_row(root / LOG, exp_id, result=format_result(info["metrics"]))
    return info
