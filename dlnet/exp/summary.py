"""One row per experiment for a table (dashboard, MCP `list`) and the words of `dlnet exp status`.

Everything here only reads: the registry, the runs of the worktree and the baseline on main. The
verdict shown is provisional: the same arithmetic as the merge gate (`gate._verdict_part`), so a
row never says "better" for a result the gate would not call better, and it says so ("not
validated") until `validate` has looked at this very commit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..gitops import guard
from . import gate, lifecycle, mergetree, registry, verdict
from .errors import ExpError
from .paths import project_root

KINDS = ("better", "tie", "worse", "too_few_seeds", "seeds_differ")


def provisional(path: Path | str, exp_id: str) -> dict[str, Any]:
    """`{kind, text, metric, mean, seeds, baseline}` of the runs now in the worktree.

    `kind` is `better`, `tie`, `worse`, `too_few_seeds`, `seeds_differ`, `no_runs`, `no_baseline`,
    `missing` (no worktree) or `merged`/`rejected` (finished experiments have no provisional
    verdict). `text` is the sentence `dlnet exp status` prints."""
    root = project_root(path)
    entry = registry.require(root, exp_id)
    out: dict[str, Any] = {"kind": "", "text": "", "metric": None, "mean": None, "seeds": [],
                           "baseline": None}  # fmt: skip
    if entry["state"] != "active":
        out.update(kind=entry["state"], text=f"{entry['state']}: no provisional verdict")
        return out
    wt = root / entry["path"]
    head = mergetree.rev(root, entry["branch"]) if wt.is_dir() else None
    part = gate._verdict_part(root, entry, guard.default_branch(root), head, gate.Options())
    v, base = part["v"], part["baseline"]
    if not wt.is_dir() or head is None:
        out.update(kind="missing", text="no worktree: `dlnet exp update` restores it")
    elif part["n_runs"] == 0:
        out.update(kind="no_runs", text=f"no runs yet: train in runs/{exp_id}/, at least 3 seeds")
    elif v is None:
        out.update(kind="no_baseline", text=f"no verdict yet: {part['error']}")
    else:
        out.update(kind=v["verdict"], metric=v["metric"], mean=v["mean_exp"],
                   seeds=v["exp_seeds"], baseline=base["id"] if base else None)  # fmt: skip
        out["text"] = _words(v, base, int(entry.get("validations", 0)))
    return out


def _words(v: dict[str, Any], base: dict[str, Any] | None, validations: int) -> str:
    kind = v["verdict"]
    if kind in ("too_few_seeds", "seeds_differ"):
        return f"{kind.replace('_', ' ')}: {v['reason']}"
    shown = (f"{v['metric']} {v['mean_exp']:.4f} vs {base['id'] if base else '-'} "
             f"{v['mean_baseline']:.4f} (n={v['n']}, {verdict.mode_words(v['mode'])})")  # fmt: skip
    seen = f"validated {validations}x" if validations else "not validated"
    return f"provisional {kind}: {shown}; {seen}"


def _mlflow(entry: dict[str, Any], row: dict[str, str] | None) -> dict[str, str] | None:
    """The MLflow link of an experiment: the URL in its log row, else the server's experiment list
    when MLflow is configured (`MLFLOW_TRACKING_URI`), else None."""
    from .. import mlflow_log

    cell = (row or {}).get("mlflow", "") or ""
    if cell.startswith(("http://", "https://")):
        return {"url": cell, "name": entry["mlflow_experiment"]}
    cfg = mlflow_log.settings()
    if cfg is None:
        return None
    return {"url": f"{cfg['uri']}/#/experiments", "name": entry["mlflow_experiment"]}


def _best(
    entry: dict[str, Any], prov: dict[str, Any], runs: list[dict[str, Any]]
) -> dict[str, Any]:
    """`{metric, value, seeds}`: the mean over the seeds of the metric the verdict uses; without a
    verdict, the best finished run's first validation metric."""
    if prov["mean"] is not None:
        return {"metric": prov["metric"], "value": prov["mean"], "seeds": prov["seeds"]}
    done = [r for r in runs if r["status"] == "done"]
    best: dict[str, Any] = {"metric": None, "value": None, "seeds": []}
    for run in done:
        for key, value in sorted(run["metrics"].items()):
            if verdict.is_validation(key) and isinstance(value, (int, float)):
                best.update(metric=key, value=float(value))
                best["seeds"] = sorted(r["seed"] for r in done if isinstance(r["seed"], int))
                return best
    return best


def rows(path: Path | str) -> list[dict[str, Any]]:
    """The experiments table: `lifecycle.list_experiments` plus `runs` (count), `best`,
    `provisional`, `last_validate`, `merge_ready` (why not, "" when it is) and `mlflow`."""
    root = project_root(path)
    target = guard.default_branch(root)
    tip = mergetree.rev(root, f"refs/heads/{target}") or ""
    log = {r["ID"]: r for r in lifecycle.log_rows(root, target)}
    out = []
    for view in lifecycle.list_experiments(root):
        exp_id = view["id"]
        try:
            runs = lifecycle.runs(root, exp_id) if view["exists"] else []
            prov = provisional(root, exp_id)
        except ExpError as exc:  # a row that cannot be read is shown, never dropped
            runs, prov = [], {"kind": "error", "text": str(exc), "mean": None, "seeds": []}
        ready = gate.merge_ready(view, view["head"], tip) if view["state"] == "active" else (
            f"{view['state']}: nothing to merge")  # fmt: skip
        out.append({**view, "runs": len(runs), "best": _best(view, prov, runs),
                    "provisional": prov, "merge_ready": ready, "target": target,
                    "target_tip": tip, "last_validate": view.get("last_validate"),
                    "mlflow": _mlflow(view, log.get(exp_id))})  # fmt: skip
    return out
