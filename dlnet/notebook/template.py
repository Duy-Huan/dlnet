"""Notebook structure contract: bootstrap cell, canonical step order, multi-seed verdict,
and generated results sentence (never hand-typed).

Statistical comparisons delegate to `dlnet.stats` (paired t-test, Student 1908; Holm 1979
step-down family-wise error correction).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import stats

BOOTSTRAP_MARKER = "# dlnet:bootstrap"

REQUIRED_STEPS: tuple[str, ...] = (
    "Load and visualize",
    "Profile and honest split",
    "Standard baselines",
    "Design a new network with DLNet",
    "Load the designed model as a baseline row",
    "Benchmark",
    "Results",
    "References",
)


def bootstrap_cell(example_id: str, seed: int = 0) -> str:
    """Generate the first code cell of an example notebook."""
    return "\n".join(
        [
            BOOTSTRAP_MARKER,
            "from pathlib import Path",
            "import json",
            "import numpy as np",
            "import torch",
            "",
            f"EXAMPLE_ID = {example_id!r}",
            f"SEED = {int(seed)}",
            "OUT_DIR = Path.cwd()",
            'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
            "np.random.seed(SEED)",
            "torch.manual_seed(SEED)",
        ]
    )


def benchmark_verdict(
    designed_scores: list[float],
    baseline_scores: dict[str, list[float]],
    *,
    metric: str = "accuracy",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare a designed network against baselines using `dlnet.stats` (paired t-test + Holm).

    Follows Student (1908) paired t-test and Holm (1979) step-down correction in `dlnet.stats`.
    """
    designed = [float(x) for x in designed_scores]
    n_seeds = len(designed)
    designed_mean = float(np.mean(designed)) if designed else None
    designed_std = float(np.std(designed, ddof=1)) if n_seeds > 1 else 0.0

    raw: list[tuple[str, list[float], dict[str, Any]]] = []
    for name, scores in baseline_scores.items():
        vals = [float(x) for x in scores]
        raw.append((name, vals, stats.paired(designed, vals)))

    p_adj_list = stats.holm([item[2]["p"] for item in raw])
    comparisons = []
    for (name, vals, pair), p_adj in zip(raw, p_adj_list):
        base_mean = float(np.mean(vals)) if vals else None
        base_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        comparisons.append(
            {
                "baseline": name,
                "baseline_mean": base_mean,
                "baseline_std": base_std,
                "n": pair["n"],
                "diff": pair["diff"],
                "t": pair["t"],
                "p": pair["p"],
                "p_adj": p_adj,
                "verdict": stats.verdict(pair["diff"], p_adj, alpha=alpha),
            }
        )
    return {
        "metric": metric,
        "n_seeds": n_seeds,
        "alpha": alpha,
        "designed_mean": designed_mean,
        "designed_std": designed_std,
        "comparisons": comparisons,
    }


def format_results_sentence(benchmark: dict[str, Any]) -> str:
    """Generate a factual results sentence from computed benchmark numbers."""
    n = int(benchmark.get("n_seeds", 0))
    metric = str(benchmark.get("metric", "metric"))
    d_mean = benchmark.get("designed_mean")
    if n == 0 or d_mean is None:
        return f"No benchmark runs were recorded for {metric}."
    d_std = float(benchmark.get("designed_std", 0.0))
    head = (
        f"Across {n} seeds, the DLNet-designed network achieved {metric} "
        f"{d_mean:.4f} +/- {d_std:.4f}"
        if n > 1
        else f"Indicative, single seed: the DLNet-designed network achieved {metric} {d_mean:.4f}"
    )
    parts = []
    for c in benchmark.get("comparisons", []):
        b_mean = c.get("baseline_mean")
        b_txt = f"{b_mean:.4f}" if b_mean is not None else "n/a"
        parts.append(f"{c['baseline']} ({b_txt}: {c['verdict']})")
    if not parts:
        return head + "."
    return head + " compared with " + ", ".join(parts) + "."


def skeleton(field: str, topic: str, title: str, summary: str, seed: int = 0) -> str:
    """Return a starter percent-format `example.py` following the canonical 8-step order."""
    example_id = f"{field}/{topic}"
    return "\n".join(
        [
            "# %%",
            bootstrap_cell(example_id, seed=seed),
            "",
            "# %% [markdown]",
            f"# # {title}",
            "#",
            f"# {summary}",
            "",
            "# %% [markdown]",
            "# ## 1. Load and visualize",
            "#",
            "# Load the dataset and inspect its shapes and class balance.",
            "",
            "# %%",
            "# Load dataset here",
            "",
            "# %% [markdown]",
            "# ## 2. Profile and honest split",
            "#",
            "# Profile the dataset and create a leak-free train/validation/test split.",
            "",
            "# %%",
            "# Split dataset here",
            "",
            "# %% [markdown]",
            "# ## 3. Standard baselines",
            "#",
            "# Evaluate standard reference baselines on the same split.",
            "",
            "# %%",
            "# Evaluate standard baselines here",
            "",
            "# %% [markdown]",
            "# ## 4. Design a new network with DLNet",
            "#",
            "# Run `dlnet` to design a candidate architecture under the chosen budget.",
            "",
            "# %%",
            "# Run DLNet design here",
            "",
            "# %% [markdown]",
            "# ## 5. Load the designed model as a baseline row",
            "#",
            "# Load the designed network into the same evaluation protocol as the baselines.",
            "",
            "# %%",
            "# Load designed model here",
            "",
            "# %% [markdown]",
            "# ## 6. Benchmark",
            "#",
            "# Compare multi-seed runs with `dlnet.stats` (paired t-test and Holm correction).",
            "",
            "# %%",
            "from dlnet.notebook.template import benchmark_verdict, format_results_sentence",
            "",
            'benchmark = benchmark_verdict([0.85, 0.86, 0.84], {"baseline": [0.75, 0.76, 0.74]})',
            "",
            "# %% [markdown]",
            "# ## 7. Results",
            "#",
            "# Generate the results sentence directly from computed numbers.",
            "",
            "# %%",
            "sentence = format_results_sentence(benchmark)",
            "print(sentence)",
            '(OUT_DIR / "results.json").write_text(',
            '    json.dumps({"benchmark": benchmark, "sentence": sentence}, indent=2), encoding="utf-8"',
            ")",
            "",
            "# %% [markdown]",
            "# ## 8. References",
            "#",
            "# - Student (1908), *The Probable Error of a Mean*, Biometrika.",
            "# - Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics.",
            "",
        ]
    )
