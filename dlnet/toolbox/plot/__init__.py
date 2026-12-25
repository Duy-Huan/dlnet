"""DLNet plotting and comparison toolbox (SVG-first, stdlib only).

Group 1 (design comparison):
    ``ranking_bars``, ``paired_difference``, ``verdict_strip``, ``cd_diagram``,
    ``seed_variance``, ``pareto_front``, ``learning_curves``, ``budget_vs_score``.

Group 2 (classification diagnostics):
    ``confusion_matrix``, ``per_class_metrics``, ``oa_aa_kappa``,
    ``roc_curve``, ``pr_curve``, ``calibration_curve``.
"""

from __future__ import annotations

from typing import Any

from .compare import (
    budget_vs_score,
    cd_diagram,
    learning_curves,
    paired_difference,
    pareto_front,
    ranking_bars,
    seed_variance,
    verdict_strip,
)
from .core import PALETTE, Figure
from .diagnostics import (
    calibration_curve,
    confusion_matrix,
    oa_aa_kappa,
    per_class_metrics,
    pr_curve,
    roc_curve,
)
from .run_data import load_run, render_from_run

PLOTS: dict[str, dict[str, Any]] = {
    "ranking_bars": {
        "group": "compare",
        "fn": ranking_bars,
        "from_run": True,
        "summary": "Horizontal ranking bars with confidence intervals over seeds.",
    },
    "paired_difference": {
        "group": "compare",
        "fn": paired_difference,
        "from_run": True,
        "summary": "Paired-difference intervals vs best baseline with noise band and Holm marks.",
    },
    "verdict_strip": {
        "group": "compare",
        "fn": verdict_strip,
        "from_run": True,
        "summary": "Compact verdict strip showing status badge and val/test margins vs noise.",
    },
    "cd_diagram": {
        "group": "compare",
        "fn": cd_diagram,
        "from_run": False,
        "summary": "Friedman/Nemenyi critical difference diagram across datasets (Demsar 2006).",
    },
    "seed_variance": {
        "group": "compare",
        "fn": seed_variance,
        "from_run": True,
        "summary": "Per-seed strip plot with mean and +/- 1 SD whiskers.",
    },
    "pareto_front": {
        "group": "compare",
        "fn": pareto_front,
        "from_run": True,
        "summary": "Score vs parameter/cost scatter highlighting the non-dominated Pareto front.",
    },
    "learning_curves": {
        "group": "compare",
        "fn": learning_curves,
        "from_run": True,
        "summary": "Learning curves of training trials (--run trials/<id>, or --run trials for all).",
    },
    "budget_vs_score": {
        "group": "compare",
        "fn": budget_vs_score,
        "from_run": True,
        "summary": "Score against the training time of trials (--run trials/<id>, or --run trials).",
    },
    "confusion_matrix": {
        "group": "diagnostics",
        "fn": confusion_matrix,
        "from_run": False,
        "summary": "Counts or normalised confusion matrix heatmap.",
    },
    "per_class_metrics": {
        "group": "diagnostics",
        "fn": per_class_metrics,
        "from_run": False,
        "summary": "Grouped per-class precision, recall, and F1 bars.",
    },
    "oa_aa_kappa": {
        "group": "diagnostics",
        "fn": oa_aa_kappa,
        "from_run": False,
        "summary": "Overall Accuracy, Average Accuracy, and Cohen's Kappa summary.",
    },
    "roc_curve": {
        "group": "diagnostics",
        "fn": roc_curve,
        "from_run": False,
        "summary": "One-vs-rest and macro-averaged ROC curves with AUC.",
    },
    "pr_curve": {
        "group": "diagnostics",
        "fn": pr_curve,
        "from_run": False,
        "summary": "One-vs-rest and macro-averaged Precision-Recall curves with Average Precision.",
    },
    "calibration_curve": {
        "group": "diagnostics",
        "fn": calibration_curve,
        "from_run": False,
        "summary": "Reliability diagram and Expected Calibration Error (Guo et al. 2017).",
    },
}


def list_plots() -> list[dict[str, Any]]:
    """Return metadata records for every registered plot function."""
    return [
        {
            "name": name,
            "group": meta["group"],
            "from_run": bool(meta["from_run"]),
            "summary": str(meta["summary"]),
        }
        for name, meta in PLOTS.items()
    ]


__all__ = [
    "PALETTE",
    "PLOTS",
    "Figure",
    "budget_vs_score",
    "calibration_curve",
    "cd_diagram",
    "confusion_matrix",
    "learning_curves",
    "list_plots",
    "load_run",
    "oa_aa_kappa",
    "paired_difference",
    "pareto_front",
    "per_class_metrics",
    "pr_curve",
    "ranking_bars",
    "render_from_run",
    "roc_curve",
    "seed_variance",
    "verdict_strip",
]
