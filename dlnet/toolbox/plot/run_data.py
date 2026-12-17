"""Read existing DLNet run artifacts (`leaderboard.json`, `metrics.jsonl`, `profile.json`) for plots."""

from __future__ import annotations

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
        obj = json.loads(line)
        if "epoch" in obj:
            rows.append(obj)
    return rows


def _load_metrics(root: Path) -> dict[str, list[dict[str, Any]]]:
    tracks: dict[str, list[dict[str, Any]]] = {}
    top_metrics = root / "metrics.jsonl"
    if top_metrics.is_file():
        rows = _parse_metrics_file(top_metrics)
        if rows:
            tracks[root.name] = rows
    trials_dir = root / "trials"
    if trials_dir.is_dir():
        for mf in sorted(trials_dir.glob("*/metrics.jsonl")):
            rows = _parse_metrics_file(mf)
            if rows:
                tracks[mf.parent.name] = rows
    return tracks


def _row_scores(row: dict[str, Any]) -> list[float]:
    runs = row.get("runs") or {}
    val_runs = runs.get("val")
    if val_runs:
        return [float(x) for x in val_runs]
    return [float(row["val_mean"])]


def render_from_run(name: str, run_dir: str | Path) -> Figure:
    """Render plot ``name`` directly from an existing DLNet run directory."""
    bundle = load_run(run_dir)
    board = bundle["leaderboard"]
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
        best_ref = max(refs, key=lambda x: float(x["val"])) if refs else None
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

    if name == "learning_curves":
        metrics: dict[str, list[dict[str, Any]]] = bundle["metrics"]
        if not metrics:
            raise CliError(
                f"{run_dir}: no metrics.jsonl found for learning_curves",
                error_id="E-FILE-MISSING",
            )
        curves: dict[str, list[tuple[float, float]]] = {}
        for tname, rows in metrics.items():
            curve_pts = [
                (float(r["epoch"]), float(r.get("val", r.get("val_score", 0.0)))) for r in rows
            ]
            curves[tname] = curve_pts
        return compare.learning_curves(curves, metric=metric)

    if name == "budget_vs_score":
        metrics = bundle["metrics"]
        if not metrics:
            raise CliError(
                f"{run_dir}: no metrics.jsonl found for budget_vs_score",
                error_id="E-FILE-MISSING",
            )
        series: dict[str, list[tuple[float, float]]] = {}
        for tname, rows in metrics.items():
            budget_pts = [
                (
                    float(r.get("elapsed_s", r.get("seconds", r["epoch"]))),
                    float(r.get("val", r.get("val_score", 0.0))),
                )
                for r in rows
            ]
            series[tname] = budget_pts
        return compare.budget_vs_score(series, budget_unit="seconds", metric=metric)

    raise CliError(
        f"plot {name!r} cannot be rendered directly from a run folder; call it from Python with prediction arrays",
        error_id="E-ARGS-INVALID",
    )
