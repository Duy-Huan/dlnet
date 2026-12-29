"""Read existing DLNet run artifacts (`leaderboard.json`, `metrics.jsonl`, `profile.json`) for plots."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from dlnet.cli_util import CliError

from . import compare
from .core import Figure


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Load `leaderboard.json`, optional `profile.json`, and `metrics.jsonl` tracks from ``run_dir``."""
    root = Path(run_dir)
    board_path = root / "leaderboard.json"
    if not board_path.is_file():
        raise CliError(
            f"{root}: no leaderboard.json here; run `dlnet design ... --out {root}` first",
            error_id="E-NO-LEADERBOARD",
        )
    board = _load_json(board_path)
    profile_path = root / "profile.json"
    profile = _load_json(profile_path) if profile_path.is_file() else {}
    metrics = _load_metrics(root)
    return {"leaderboard": board, "profile": profile, "metrics": metrics}


def _parse_metrics_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        with contextlib.suppress(ValueError):  # the training may be writing this line now
            obj = json.loads(line)
            if "epoch" in obj:
                rows.append(obj)
    return rows


def _load_metrics(root: Path) -> dict[str, list[dict[str, Any]]]:
    """`{name: epoch rows}` of a training trial (`trials/<id>`), of the folder `trials`, or of a run
    folder that has them inside."""
    tracks: dict[str, list[dict[str, Any]]] = {}
    for pattern in ("metrics.jsonl", "*/metrics.jsonl", "trials/*/metrics.jsonl"):
        for path in sorted(root.glob(pattern)):
            rows = _parse_metrics_file(path)
            if rows:
                tracks[path.parent.name] = rows
    return tracks


def _curves(name: str, root: Path) -> Figure:
    """`learning_curves` and `budget_vs_score`: from the epochs of trainings, no leaderboard needed."""
    board = root / "leaderboard.json"
    metric = (
        str(_load_json(board).get("metric", "score")) if board.is_file() else "validation score"
    )
    series: dict[str, list[tuple[float, float]]] = {}
    for track, rows in _load_metrics(root).items():
        points, spent = [], 0.0
        for r in rows:
            spent += float(r.get("seconds") or 0.0)  # the time of this epoch
            val = r.get("val", r.get("val_score"))
            if val is not None:  # null: the training diverged
                at = r["epoch"] if name == "learning_curves" else r.get("elapsed_s", spent)
                points.append((float(at), float(val)))
        if points:
            series[track] = points
    if not series:
        raise CliError(
            f"{root}: no epochs recorded here (metrics.jsonl). A design run keeps final scores only: "
            "give a training trial (`trials/<id>`, see `dlnet trials list`) or the folder `trials`",
            error_id="E-FILE-MISSING",
        )
    if name == "learning_curves":
        return compare.learning_curves(series, metric=metric)
    return compare.budget_vs_score(series, budget_unit="seconds", metric=metric)


def _row_scores(row: dict[str, Any]) -> list[float]:
    runs = row.get("runs") or {}
    val_runs = runs.get("val")
    if val_runs:
        return [float(x) for x in val_runs]
    return [float(row["val_mean"])]


def render_from_run(name: str, run_dir: str | Path) -> Figure:
    """Render plot ``name`` from a DLNet run folder (the two curve plots: from training trials)."""
    if name in ("learning_curves", "budget_vs_score"):
        return _curves(name, Path(run_dir))
    board = load_run(run_dir)["leaderboard"]
    metric = str(board.get("metric", "score"))
    top_k: list[dict[str, Any]] = list(board.get("top_k") or [])
    refs: list[dict[str, Any]] = list(board.get("reference") or [])

    if name == "ranking_bars":
        rows = [
            {
                "name": r["name"],
                "val_mean": r["val_mean"],
                "val_noise": r.get("val_noise", r.get("val_std", 0.0)),
                "n_runs": r.get("n_runs", 1),
            }
            for r in top_k
        ]
        return compare.ranking_bars(rows, metric=metric)

    if name == "paired_difference":
        valid_refs = [x for x in refs if x.get("val") is not None]  # None: it failed on this data
        best_ref = max(valid_refs, key=lambda x: float(x["val"])) if valid_refs else None
        base_name = str(best_ref["name"]) if best_ref else top_k[-1]["name"]
        base_val = float(best_ref["val"]) if best_ref else float(top_k[-1]["val_mean"])
        n_base = max(len(_row_scores(r)) for r in top_k)
        base_scores = [base_val] * n_base
        cands = {str(r["name"]): _row_scores(r) for r in top_k}
        noise = float((board.get("verdict") or {}).get("val_noise", 0.0))
        return compare.paired_difference(
            cands, base_scores, baseline_name=base_name, noise_threshold=noise, metric=metric
        )

    if name == "verdict_strip":
        return compare.verdict_strip(board.get("verdict") or {})

    if name == "seed_variance":
        return compare.seed_variance({str(r["name"]): _row_scores(r) for r in top_k}, metric=metric)

    if name == "pareto_front":
        pts = [
            {"name": r["name"], "params": float(r["params"]), "score": float(r["val_mean"])}
            for r in top_k
        ]
        return compare.pareto_front(pts, cost_key="params", score_key="score", metric=metric)

    raise CliError(
        f"plot {name!r} cannot be rendered directly from a run folder; call it from Python with prediction arrays",
        error_id="E-ARGS-INVALID",
    )
