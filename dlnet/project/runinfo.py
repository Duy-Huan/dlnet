"""What a run records: git state, merged config, its `run.json` and the experiment's row in the log.

One run is one seed: `runs/<ID>/seed-<N>/run.json`. The log row holds the mean over the seeds.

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
PROJECT_FILE = "dlnet.project.yaml"
OUTPUTS = (LOG, "paper/")  # written by runs, so they do not make the tree "dirty"


def _git(root: Path, *args: str) -> str | None:
    # only a folder with `.git` is a repository: the `config` of a bare one, plain files that anybody
    # can put into a shared folder, names commands that `git status` runs
    try:
        res = subprocess.run(
            ["git", "-c", "safe.bareRepository=explicit", "-C", str(root), *args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


def git_state(root: Path | str) -> dict[str, Any]:
    """`{git, commit, dirty}`; outside a repository (or before a first commit) `dirty` is true."""
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "-z", "--untracked-files=all")
    if head is None or status is None:
        return {"git": False, "commit": "", "dirty": True}
    prefix = (_git(root, "rev-parse", "--show-prefix") or "").strip()
    outputs = tuple(prefix + o for o in OUTPUTS)
    entries, changed = iter(status.split("\0")), []
    for entry in entries:
        if entry:
            changed.append(entry[3:])
            if "R" in entry[:2] or "C" in entry[:2]:
                changed.append(next(entries))  # the old name of a renamed file
    dirty = any(not p.startswith(outputs) for p in changed)
    return {"git": True, "commit": head.strip(), "dirty": dirty}


def check_code(root: Path | str) -> None:
    """Refuse to record a run of `root` when Python imported the package from another checkout: an
    editable install points at the main checkout, so in an experiment worktree the run would measure
    main's code under the experiment's commit."""
    root, here = Path(root).resolve(), Path(__file__).resolve()  # .../src/<package>/lib/runinfo.py
    package = here.parent.parent
    own = root / "src" / package.name
    if own.is_dir() and own != package:
        raise RuntimeError(
            f"this Python imports {package.name} from {package}, not from {own}: the run would not "
            "measure the code of this checkout. Start it with `python scripts/train.py` of this "
            f"folder, or put {own.parent} first on PYTHONPATH"
        )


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


def seeds_of(cfg: dict[str, Any]) -> list[int]:
    """The seeds an experiment is trained with: `seeds` of the config, else its one `seed`."""
    seeds = [int(s) for s in (cfg.get("seeds") or [cfg.get("seed", 0)])]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"a seed is listed twice: {seeds}")
    return seeds


def run_dir(root: Path | str, exp_id: str, seed: int | None = None) -> Path:
    """`runs/<ID>/seed-<seed>`, or `runs/<ID>` for a run without a seed folder."""
    base = Path(root) / "runs" / exp_id
    return base if seed is None else base / f"seed-{seed}"


def config_digest(cfg: dict[str, Any]) -> str:
    """sha256 of the merged config, key order ignored."""
    text = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_result(metrics: dict[str, Any]) -> str:
    """`name=value; name=value` for the `result` cell (`-` when empty)."""
    parts = [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()]
    return "; ".join(parts) or explog.EMPTY


def _over_seeds(root: Path, info: dict[str, Any]) -> dict[str, Any]:
    """The metrics of the log row: of this run, or the mean over the finished runs of the experiment
    from the same commit, with their number as `seeds`. A `--allow-dirty` run did not measure the
    code of its commit, so it never counts together with clean runs (a run.json without `dirty` is
    clean). `config_sha256` cannot decide here: the seed is part of it."""
    files = sorted((root / "runs" / info["id"]).rglob("run.json"))
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    same = [
        r["metrics"]
        for r in runs
        if r.get("status") == "done"
        and r.get("commit") == info["commit"]
        and bool(r.get("dirty")) == bool(info.get("dirty"))
    ]
    if len(same) < 2:
        return dict(info["metrics"])
    shared = [k for k in info["metrics"] if all(isinstance(m.get(k), (int, float)) for m in same)]
    return {**{k: sum(m[k] for m in same) / len(same) for k in shared}, "seeds": len(same)}


def _commit_cell(state: dict[str, Any]) -> str:
    return (state["commit"][:12] or "none") + ("+dirty" if state.get("dirty") else "")


def split_digest(root: Path | str, cfg: dict[str, Any]) -> str:
    """sha256 of the split file the config names (`data.splits`), `""` when there is none."""
    name = (cfg.get("data") or {}).get("splits") if isinstance(cfg.get("data"), dict) else None
    path = Path(root) / str(name) if name else None
    if path is None or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_name(root: Path | str) -> str:
    """The `name` in `dlnet.project.yaml` (else of the folder): a worktree has the ID as its folder."""
    import yaml

    path = Path(root) / PROJECT_FILE
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    name = saved.get("name") if isinstance(saved, dict) else None
    return str(name or Path(root).resolve().name)


def mlflow_run(root: Path | str, cfg: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """What `mlflow_log.project_run` needs to know about one seed: the run is `E012-seed-1` in the
    MLflow experiment `<project>/E012`, with the experiment, branch, commit and seed as tags."""
    exp_id = str(cfg["id"])
    return {
        "name": f"{exp_id}-seed-{cfg['seed']}",
        "experiment": f"{project_name(root)}/{exp_id}",
        "tags": {
            "dlnet.package": project_name(root),
            "dlnet.exp": exp_id,
            "dlnet.branch": run_context(root)["branch"] or explog.EMPTY,
            "dlnet.commit": _commit_cell(state),
            "dlnet.seed": cfg["seed"],
        },
    }


def write_config(folder: Path, cfg: dict[str, Any]) -> None:
    """The merged config of a run as `config.yaml` (JSON text, which is YAML) next to its results."""
    text = json.dumps(cfg, indent=2, default=str) + "\n"
    (folder / "config.yaml").write_text(text, encoding="utf-8")


def finish_run(
    root: Path | str,
    exp_id: str,
    *,
    cfg: dict[str, Any],
    state: dict[str, Any],
    metrics: dict[str, Any],
    status: str = "done",
    mlflow: str = "",
    folder: Path | None = None,
    env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `run.json` in `folder` (`run_dir(...)`; default `runs/<exp_id>`) and fill the log row:
    commit, data, status, and the result over the seeds trained so far. `mlflow` is the page of the
    run; the log row links the MLflow experiment, where every seed is. `env` (device, threads,
    torch build, seconds) is what `dlnet pack` needs to pick the tolerance of a number."""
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
        "mlflow": mlflow,
        "status": status,
        "env": env or {},
    }
    folder = folder or run_dir(root, exp_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    explog.update_row(
        root / LOG,
        exp_id,
        commit=_commit_cell(state),
        data=data[:12],
        result=format_result(_over_seeds(root, info)),
        mlflow=mlflow.rsplit("/runs/", 1)[0] or explog.EMPTY,
        status=status,
    )
    return info


def add_metrics(
    root: Path | str, exp_id: str, metrics: dict[str, Any], *, folder: Path | None = None
) -> dict[str, Any]:
    """Merge `metrics` (for example `test_acc` from `eval.py`) into the run and the log row."""
    root = Path(root)
    path = (folder or run_dir(root, exp_id)) / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"{exp_id} has no run yet: {path}")
    info = json.loads(path.read_text(encoding="utf-8"))
    info["metrics"] = {**info["metrics"], **metrics}
    path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    explog.update_row(
        root / LOG,
        exp_id,
        commit=_commit_cell(info),  # the row names the commit (and `+dirty`) its result is from
        result=format_result(_over_seeds(root, info)),
    )
    return info
