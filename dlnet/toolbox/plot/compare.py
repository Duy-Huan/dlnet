"""Group 1: Design comparison figures (SVG-first, stdlib only; stats via ``dlnet.stats``).

Functions:
- :func:`ranking_bars`: horizontal ranking bars with confidence intervals over seeds.
- :func:`paired_difference`: paired-difference intervals vs a baseline with noise band and Holm marks.
- :func:`verdict_strip`: visual summary of a DLNet honest-evaluation verdict.
- :func:`cd_diagram`: Friedman/Nemenyi critical difference diagram (Demsar 2006, JMLR 7:1-30).
- :func:`seed_variance`: per-seed strip plot with mean and standard deviation whiskers.
- :func:`pareto_front`: score vs compute cost (params/FLOPs) with non-dominated Pareto front.
- :func:`learning_curves`: multi-series epoch vs metric overlay with optional same-epoch marker.
- :func:`budget_vs_score`: score progression as a function of compute budget.
"""

from __future__ import annotations

import math
from typing import Any

from dlnet import stats

from .core import (
    COLOR_MUTED,
    COLOR_NEG,
    COLOR_POS,
    COLOR_WARN,
    PALETTE,
    Figure,
    circle,
    group,
    line,
    nice_ticks,
    polyline,
    rect,
    scale_linear,
    svg_doc,
    text,
)

# Two-sided 95% Student-t critical values for df = 1..30 (exact to 3 decimal places).
_T_CRIT_95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}  # fmt: skip

# Demsar (2006) Table 5: Critical values q_alpha for the two-tailed Nemenyi test (k = 2..10).
_NEMENYI_Q: dict[float, dict[int, float]] = {
    0.05: {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
    },
    0.10: {
        2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589,
        7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920,
    },
}  # fmt: skip


def _t_crit(df: int) -> float:
    return _T_CRIT_95.get(df, 1.960)


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


def _fmt_tick(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"{v / 1_000:.1f}k"
    return f"{v:.3g}"


def ranking_bars(
    rows: list[dict[str, Any]],
    *,
    metric: str = "score",
    higher_is_better: bool = True,
    title: str = "Model ranking with confidence intervals",
) -> Figure:
    """Horizontal bar chart of model scores with 95% t-intervals (or noise bounds) over seeds."""
    if not rows:
        raise ValueError("ranking_bars requires a non-empty list of rows")

    entries: list[dict[str, Any]] = []
    for r in rows:
        name = str(r["name"])
        raw_scores = r.get("scores")
        if raw_scores:
            vals = [float(x) for x in raw_scores]
            n = len(vals)
            mean, sd = _mean_std(vals)
            half = (
                _t_crit(n - 1) * (sd / math.sqrt(n)) if n >= 2 else float(r.get("val_noise", 0.0))
            )
        else:
            mean = float(r["val_mean"])
            half = float(r.get("val_noise", r.get("val_std", 0.0)))
            n = int(r.get("n_runs", r.get("n_seeds", 1)))
        entries.append(
            {
                "name": name,
                "mean": mean,
                "ci_low": mean - half,
                "ci_high": mean + half,
                "n_seeds": n,
            }
        )

    entries.sort(key=lambda e: e["mean"], reverse=higher_is_better)

    width = 640
    left, right, top, bottom = 150, 70, 48, 48
    row_h = 34
    height = top + bottom + row_h * len(entries)
    plot_w = width - left - right

    lo = min(min(e["ci_low"] for e in entries), 0.0)
    hi = max(e["ci_high"] for e in entries)
    ticks = nice_ticks(lo, hi, count=5)
    d0, d1 = ticks[0], ticks[-1]

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in ticks:
        x = scale_linear(tk, d0, d1, left, left + plot_w)
        els.append(line(x, top, x, height - bottom, cls="grid"))
        els.append(text(x, height - bottom + 16, _fmt_tick(tk), anchor="middle", cls="tick"))
    els.append(line(left, top, left, height - bottom, cls="axis"))
    els.append(line(left, height - bottom, left + plot_w, height - bottom, cls="axis"))
    els.append(text(left + plot_w / 2, height - 10, metric, anchor="middle", cls="axis-label"))

    x_zero = scale_linear(max(d0, 0.0), d0, d1, left, left + plot_w)
    for i, e in enumerate(entries):
        cy = top + i * row_h + row_h / 2
        x_mean = scale_linear(e["mean"], d0, d1, left, left + plot_w)
        x_lo = scale_linear(e["ci_low"], d0, d1, left, left + plot_w)
        x_hi = scale_linear(e["ci_high"], d0, d1, left, left + plot_w)
        bar_x = min(x_zero, x_mean)
        bar_w = abs(x_mean - x_zero)
        col = PALETTE[0] if i == 0 else PALETTE[5]
        els.append(rect(bar_x, cy - 9, bar_w, 18, fill=col, rx=2, opacity=0.88))
        els.append(line(x_lo, cy, x_hi, cy, stroke="var(--dlnet-fg)", width=1.6))
        els.append(line(x_lo, cy - 4, x_lo, cy + 4, stroke="var(--dlnet-fg)", width=1.4))
        els.append(line(x_hi, cy - 4, x_hi, cy + 4, stroke="var(--dlnet-fg)", width=1.4))
        els.append(text(left - 8, cy + 4, e["name"], anchor="end", cls="label"))
        els.append(
            text(
                x_hi + 6,
                cy + 4,
                f"{e['mean']:.4f} (n={e['n_seeds']})",
                anchor="start",
                cls="muted",
            )
        )

    top_e = entries[0]
    single_note = (
        " Includes single-seed entries; seed-to-seed variance is unknown for n=1."
        if any(e["n_seeds"] < 2 for e in entries)
        else ""
    )
    caption = (
        f"Top ranked model is {top_e['name']} ({metric} {top_e['mean']:.4f}, "
        f"interval [{top_e['ci_low']:.4f}, {top_e['ci_high']:.4f}], n={top_e['n_seeds']} seeds) "
        f"among {len(entries)} models.{single_note}"
    )
    payload = {"metric": metric, "higher_is_better": higher_is_better, "entries": entries}
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def paired_difference(
    candidates: dict[str, list[float]],
    baseline_scores: list[float],
    *,
    baseline_name: str = "baseline",
    noise_threshold: float = 0.0,
    alpha: float = 0.05,
    metric: str = "score",
    title: str = "Paired difference vs baseline",
) -> Figure:
    """Paired-difference intervals vs baseline with noise band and Holm-adjusted marks.

    Uses :func:`dlnet.stats.paired`, :func:`dlnet.stats.holm`, and :func:`dlnet.stats.verdict`.
    """
    if not candidates:
        raise ValueError("paired_difference requires a non-empty candidates mapping")

    names = list(candidates.keys())
    raw_results = [stats.paired(candidates[name], baseline_scores) for name in names]
    p_adjusted = stats.holm([r["p"] for r in raw_results])

    comparisons: list[dict[str, Any]] = []
    for name, res, p_adj in zip(names, raw_results, p_adjusted, strict=True):
        cand_vals = [float(x) for x in candidates[name]]
        base_vals = [float(x) for x in baseline_scores]
        n = min(len(cand_vals), len(base_vals))
        diffs = [cand_vals[i] - base_vals[i] for i in range(n)]
        diff = res["diff"]
        if n >= 2 and diff is not None:
            _, sd = _mean_std(diffs)
            half = _t_crit(n - 1) * (sd / math.sqrt(n))
        else:
            half = 0.0
        verd = stats.verdict(diff, p_adj, alpha=alpha)
        d_val = 0.0 if diff is None else float(diff)
        comparisons.append(
            {
                "name": name,
                "n": int(res["n"]),
                "diff": diff,
                "t": res["t"],
                "p": res["p"],
                "p_adj": p_adj,
                "verdict": verd,
                "ci_low": d_val - half,
                "ci_high": d_val + half,
            }
        )

    width = 680
    left, right, top, bottom = 150, 150, 48, 48
    row_h = 34
    height = top + bottom + row_h * len(comparisons)
    plot_w = width - left - right

    lo = min([c["ci_low"] for c in comparisons] + [-noise_threshold, 0.0])
    hi = max([c["ci_high"] for c in comparisons] + [noise_threshold, 0.0])
    ticks = nice_ticks(lo, hi, count=5)
    d0, d1 = ticks[0], ticks[-1]

    els: list[str] = [text(left, 26, f"{title} ({baseline_name})", cls="title")]
    # Shaded noise-threshold band [-noise_threshold, +noise_threshold]
    if noise_threshold > 0.0:
        bx0 = scale_linear(-noise_threshold, d0, d1, left, left + plot_w)
        bx1 = scale_linear(noise_threshold, d0, d1, left, left + plot_w)
        els.append(
            rect(bx0, top, bx1 - bx0, height - top - bottom, fill="var(--dlnet-band)", opacity=0.7)
        )

    for tk in ticks:
        x = scale_linear(tk, d0, d1, left, left + plot_w)
        els.append(line(x, top, x, height - bottom, cls="grid"))
        els.append(text(x, height - bottom + 16, _fmt_tick(tk), anchor="middle", cls="tick"))

    x_zero = scale_linear(0.0, d0, d1, left, left + plot_w)
    els.append(
        line(
            x_zero, top, x_zero, height - bottom, stroke="var(--dlnet-axis)", width=1.4, dash="4,3"
        )
    )
    els.append(line(left, height - bottom, left + plot_w, height - bottom, cls="axis"))
    els.append(
        text(
            left + plot_w / 2,
            height - 10,
            f"Paired difference in {metric} (candidate - {baseline_name})",
            anchor="middle",
            cls="axis-label",
        )
    )

    for i, c in enumerate(comparisons):
        cy = top + i * row_h + row_h / 2
        d_val = 0.0 if c["diff"] is None else float(c["diff"])
        xm = scale_linear(d_val, d0, d1, left, left + plot_w)
        xlo = scale_linear(c["ci_low"], d0, d1, left, left + plot_w)
        xhi = scale_linear(c["ci_high"], d0, d1, left, left + plot_w)
        col = (
            COLOR_POS
            if c["verdict"] == "better"
            else COLOR_NEG
            if c["verdict"] == "worse"
            else COLOR_MUTED
        )
        els.append(line(xlo, cy, xhi, cy, stroke=col, width=2.0))
        els.append(line(xlo, cy - 4, xlo, cy + 4, stroke=col, width=1.5))
        els.append(line(xhi, cy - 4, xhi, cy + 4, stroke=col, width=1.5))
        els.append(circle(xm, cy, 4.5, fill=col))
        els.append(text(left - 8, cy + 4, c["name"], anchor="end", cls="label"))
        mark = "*" if c["p_adj"] is not None and c["p_adj"] < alpha else ""
        p_txt = f"p_adj={c['p_adj']:.3g}" if c["p_adj"] is not None else c["verdict"]
        els.append(
            text(
                left + plot_w + 8,
                cy + 4,
                f"{d_val:+.4f}{mark} ({p_txt})",
                anchor="start",
                cls="muted",
            )
        )

    n_sig = sum(1 for c in comparisons if c["p_adj"] is not None and c["p_adj"] < alpha)
    caption = (
        f"Paired comparison of {len(comparisons)} candidates against {baseline_name} "
        f"(noise band +/-{noise_threshold:.4f}): {n_sig} statistically significant after "
        f"Holm correction at alpha={alpha:g}."
    )
    payload = {
        "baseline_name": baseline_name,
        "noise_threshold": float(noise_threshold),
        "alpha": float(alpha),
        "metric": metric,
        "comparisons": comparisons,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def verdict_strip(verdict_data: dict[str, Any], *, title: str = "Run verdict") -> Figure:
    """Compact horizontal verdict strip showing status badge and val/test margins vs noise."""
    best_ref = str(verdict_data.get("best_reference", "reference"))
    val_margin = float(verdict_data.get("val_margin", 0.0))
    val_noise = float(verdict_data.get("val_noise", 0.0))
    test_margin = float(verdict_data.get("test_margin", 0.0))
    test_noise = float(verdict_data.get("test_noise", 0.0))
    beats = bool(verdict_data.get("beats_reference", False))
    single_seed = bool(verdict_data.get("single_seed", False))
    indicative_win = bool(verdict_data.get("indicative_win", False))
    leaky = bool(verdict_data.get("leaky_split", False))
    optimistic = bool(verdict_data.get("test_optimistic", False))

    if optimistic:
        status, badge_text, badge_col = (
            "test_optimistic",
            "Inconclusive: optimistic test",
            COLOR_WARN,
        )
    elif leaky:
        status, badge_text, badge_col = "leaky_split", "Not reliable: leaky split", COLOR_NEG
    elif single_seed:
        status = "indicative_win" if indicative_win else "indicative_no_win"
        badge_text = (
            "Indicative win (single seed)" if indicative_win else "Indicative: no win (single seed)"
        )
        badge_col = COLOR_WARN
    elif beats:
        status, badge_text, badge_col = "beats", f"Beats {best_ref}", COLOR_POS
    else:
        status, badge_text, badge_col = "no_win", f"No significant win vs {best_ref}", COLOR_MUTED

    width, height = 640, 150
    els: list[str] = [
        text(20, 26, title, cls="title"),
        rect(20, 38, 250, 26, fill=badge_col, rx=4),
        text(145, 55, badge_text, anchor="middle", size=11, weight="bold", fill="#ffffff"),
        text(286, 55, f"Reference: {best_ref}", cls="label"),
    ]

    scale_max = max(abs(val_margin), val_noise, abs(test_margin), test_noise, 1e-6) * 1.2
    bar_x0, bar_w = 140.0, 360.0
    zero_x = scale_linear(0.0, -scale_max, scale_max, bar_x0, bar_x0 + bar_w)

    for idx, (lbl, margin, noise) in enumerate(
        (("Val margin", val_margin, val_noise), ("Test margin", test_margin, test_noise))
    ):
        cy = 92 + idx * 30
        nx0 = scale_linear(-noise, -scale_max, scale_max, bar_x0, bar_x0 + bar_w)
        nx1 = scale_linear(noise, -scale_max, scale_max, bar_x0, bar_x0 + bar_w)
        mx = scale_linear(margin, -scale_max, scale_max, bar_x0, bar_x0 + bar_w)
        els.append(text(20, cy + 4, lbl, cls="label"))
        els.append(rect(bar_x0, cy - 8, bar_w, 16, fill="var(--dlnet-panel)", rx=2))
        els.append(rect(nx0, cy - 8, nx1 - nx0, 16, fill="var(--dlnet-band)"))
        els.append(line(zero_x, cy - 10, zero_x, cy + 10, cls="axis"))
        bar_col = COLOR_POS if margin > noise else (COLOR_NEG if margin < -noise else COLOR_MUTED)
        els.append(rect(min(zero_x, mx), cy - 5, abs(mx - zero_x), 10, fill=bar_col, rx=2))
        els.append(
            text(bar_x0 + bar_w + 10, cy + 4, f"{margin:+.4f} (noise {noise:.4f})", cls="muted")
        )

    caption = (
        f"Verdict: {badge_text}. Validation margin {val_margin:+.4f} vs noise {val_noise:.4f}; "
        f"test margin {test_margin:+.4f} vs noise {test_noise:.4f}."
    )
    payload = {
        "status": status,
        "best_reference": best_ref,
        "val_margin": val_margin,
        "val_noise": val_noise,
        "test_margin": test_margin,
        "test_noise": test_noise,
        "beats_reference": beats,
        "single_seed": single_seed,
        "indicative_win": indicative_win,
        "leaky_split": leaky,
        "test_optimistic": optimistic,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def _rank_row(values: list[float], *, higher_is_better: bool) -> list[float]:
    """Assign 1-based average ranks (midranks for ties); rank 1 is best."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=higher_is_better)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_rank
        i = j + 1
    return ranks


def cd_diagram(
    scores_by_model: dict[str, list[float]],
    *,
    alpha: float = 0.05,
    higher_is_better: bool = True,
    title: str = "Critical difference diagram (Friedman / Nemenyi)",
) -> Figure:
    """Friedman test + Nemenyi critical difference diagram per Demsar (2006).

    Reference:
        Demsar, J. (2006). "Statistical Comparisons of Classifiers over Multiple Data Sets."
        Journal of Machine Learning Research, 7, 1-30 (Eq. 5, Table 5, Section 3.2.2).
    """
    k = len(scores_by_model)
    if k < 2 or k > 10:
        raise ValueError("cd_diagram supports between 2 and 10 classifiers (Demsar 2006 Table 5)")
    if alpha not in _NEMENYI_Q:
        raise ValueError(f"alpha must be one of {sorted(_NEMENYI_Q)}")
    names = list(scores_by_model.keys())
    lengths = {len(v) for v in scores_by_model.values()}
    if len(lengths) != 1:
        raise ValueError("all classifiers must have the same number of datasets")
    n_datasets = next(iter(lengths))
    if n_datasets < 1:
        raise ValueError("cd_diagram requires at least 1 dataset")

    rank_sums = [0.0] * k
    for d in range(n_datasets):
        row = [float(scores_by_model[name][d]) for name in names]
        row_ranks = _rank_row(row, higher_is_better=higher_is_better)
        for j in range(k):
            rank_sums[j] += row_ranks[j]

    avg_ranks = {name: rank_sums[j] / n_datasets for j, name in enumerate(names)}
    sum_sq = sum(r * r for r in avg_ranks.values())
    chi2_f = (12.0 * n_datasets / (k * (k + 1))) * (sum_sq - k * (k + 1) ** 2 / 4.0)
    denom = n_datasets * (k - 1) - chi2_f
    f_f: float | None = ((n_datasets - 1) * chi2_f / denom) if denom > 1e-12 else None

    q_alpha = _NEMENYI_Q[alpha][k]
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_datasets))

    ordered = sorted(names, key=lambda nm: avg_ranks[nm])
    cliques: list[list[str]] = []
    max_j = -1
    for i in range(k):
        j = i
        while j + 1 < k and avg_ranks[ordered[j + 1]] - avg_ranks[ordered[i]] <= cd + 1e-12:
            j += 1
        if j > i and j > max_j:
            cliques.append(ordered[i : j + 1])
            max_j = j

    width = 660
    left, right, axis_y = 140, 140, 74
    plot_w = width - left - right
    half_k = (k + 1) // 2
    clique_band = max(1, len(cliques)) * 12 + 12
    height = axis_y + clique_band + half_k * 26 + 34

    els: list[str] = [text(20, 26, title, cls="title")]
    # CD bar at top-left
    cd_px = scale_linear(1.0 + cd, 1.0, float(k), left, left + plot_w) - left
    els.append(line(left, 48, left + min(cd_px, plot_w), 48, stroke=PALETTE[0], width=2.4))
    els.append(line(left, 44, left, 52, stroke=PALETTE[0], width=2.0))
    els.append(
        line(
            left + min(cd_px, plot_w),
            44,
            left + min(cd_px, plot_w),
            52,
            stroke=PALETTE[0],
            width=2.0,
        )
    )
    els.append(text(left, 42, f"CD = {cd:.3f} (alpha={alpha:g})", cls="muted"))

    # Rank axis (rank 1 on right is conventional in Demsar, or rank 1 on left; we put rank 1 on left)
    els.append(line(left, axis_y, left + plot_w, axis_y, cls="axis"))
    for r_tick in range(1, k + 1):
        rx = scale_linear(float(r_tick), 1.0, float(k), left, left + plot_w)
        els.append(line(rx, axis_y - 5, rx, axis_y + 5, cls="axis"))
        els.append(text(rx, axis_y - 10, str(r_tick), anchor="middle", cls="tick"))

    # Cliques (thick bars connecting non-significantly-different groups)
    for ci, clq in enumerate(cliques):
        cy = axis_y + 14 + ci * 12
        x0 = scale_linear(avg_ranks[clq[0]], 1.0, float(k), left, left + plot_w)
        x1 = scale_linear(avg_ranks[clq[-1]], 1.0, float(k), left, left + plot_w)
        els.append(line(x0, cy, x1, cy, stroke="var(--dlnet-fg)", width=3.5))

    # Classifier callouts: best half on left, rest on right
    base_y = axis_y + clique_band + 12
    for idx, name in enumerate(ordered):
        rk = avg_ranks[name]
        rx = scale_linear(rk, 1.0, float(k), left, left + plot_w)
        if idx < half_k:
            ly = base_y + idx * 24
            els.append(
                polyline([(rx, axis_y), (rx, ly), (left - 8, ly)], stroke=PALETTE[0], width=1.2)
            )
            els.append(text(left - 12, ly + 4, f"{name} ({rk:.2f})", anchor="end", cls="label"))
        else:
            ly = base_y + (idx - half_k) * 24
            els.append(
                polyline(
                    [(rx, axis_y), (rx, ly), (left + plot_w + 8, ly)], stroke=PALETTE[1], width=1.2
                )
            )
            els.append(
                text(left + plot_w + 12, ly + 4, f"{name} ({rk:.2f})", anchor="start", cls="label")
            )

    best_name = ordered[0]
    ff_str = f"{f_f:.2f}" if f_f is not None else "inf"
    caption = (
        f"Friedman/Nemenyi CD diagram over {n_datasets} datasets and {k} methods "
        f"(chi2_F={chi2_f:.2f}, F_F={ff_str}, CD={cd:.3f} at alpha={alpha:g}); "
        f"best average rank is {best_name} ({avg_ranks[best_name]:.2f}). "
        "Caveat: Nemenyi CD diagrams depend on the pool of compared methods and can be "
        "conservative; prefer paired-difference plots for pairwise decisions."
    )
    payload = {
        "k": k,
        "n_datasets": n_datasets,
        "alpha": alpha,
        "q_alpha": q_alpha,
        "avg_ranks": avg_ranks,
        "chi2_f": chi2_f,
        "f_f": f_f,
        "cd": cd,
        "cliques": cliques,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def seed_variance(
    scores_by_model: dict[str, list[float]],
    *,
    metric: str = "score",
    title: str = "Seed-to-seed variance strip",
) -> Figure:
    """Strip plot of individual seed scores with mean marker and +/- 1 SD whiskers."""
    if not scores_by_model:
        raise ValueError("seed_variance requires a non-empty mapping")

    models: list[dict[str, Any]] = []
    all_vals: list[float] = []
    for name, raw in scores_by_model.items():
        if len(raw) == 0:
            raise ValueError(f"model {name!r} needs at least one score")
        vals = [float(x) for x in raw]
        all_vals.extend(vals)
        mean, sd = _mean_std(vals)
        models.append(
            {
                "name": name,
                "scores": vals,
                "mean": mean,
                "std": sd,
                "min": min(vals),
                "max": max(vals),
                "n": len(vals),
            }
        )

    width = 640
    left, right, top, bottom = 150, 70, 48, 48
    row_h = 36
    height = top + bottom + row_h * len(models)
    plot_w = width - left - right

    ticks = nice_ticks(min(all_vals), max(all_vals), count=5)
    d0, d1 = ticks[0], ticks[-1]

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in ticks:
        x = scale_linear(tk, d0, d1, left, left + plot_w)
        els.append(line(x, top, x, height - bottom, cls="grid"))
        els.append(text(x, height - bottom + 16, _fmt_tick(tk), anchor="middle", cls="tick"))
    els.append(line(left, top, left, height - bottom, cls="axis"))
    els.append(line(left, height - bottom, left + plot_w, height - bottom, cls="axis"))
    els.append(text(left + plot_w / 2, height - 10, metric, anchor="middle", cls="axis-label"))

    for i, m in enumerate(models):
        cy = top + i * row_h + row_h / 2
        col = PALETTE[i % len(PALETTE)]
        els.append(text(left - 8, cy + 4, m["name"], anchor="end", cls="label"))
        xm = scale_linear(m["mean"], d0, d1, left, left + plot_w)
        xlo = scale_linear(m["mean"] - m["std"], d0, d1, left, left + plot_w)
        xhi = scale_linear(m["mean"] + m["std"], d0, d1, left, left + plot_w)
        els.append(line(xlo, cy, xhi, cy, stroke="var(--dlnet-fg)", width=1.6))
        els.append(line(xm, cy - 7, xm, cy + 7, stroke="var(--dlnet-fg)", width=2.2))
        for si, val in enumerate(m["scores"]):
            vx = scale_linear(val, d0, d1, left, left + plot_w)
            offset = ((si % 3) - 1) * 4.0
            els.append(circle(vx, cy + offset, 3.5, fill=col, opacity=0.85))
        els.append(
            text(left + plot_w + 8, cy + 4, f"{m['mean']:.4f} +/- {m['std']:.4f}", cls="muted")
        )

    best = max(models, key=lambda m: m["mean"])
    single_note = (
        " Single-seed models have zero measured spread; add seeds before ranking."
        if any(m["n"] < 2 for m in models)
        else ""
    )
    caption = (
        f"Seed variance across {len(models)} models ({metric}); highest mean is {best['name']} "
        f"({best['mean']:.4f} +/- {best['std']:.4f}, n={best['n']}).{single_note}"
    )
    return Figure(
        svg_doc(width, height, els, title=title), {"metric": metric, "models": models}, caption
    )


def pareto_front(
    points: list[dict[str, Any]],
    *,
    cost_key: str = "params",
    score_key: str = "score",
    metric: str = "score",
    higher_is_better: bool = True,
    title: str = "Pareto front: score vs cost",
) -> Figure:
    """Scatter plot of cost vs score highlighting the non-dominated Pareto front."""
    if not points:
        raise ValueError("pareto_front requires a non-empty list of points")

    norm_pts: list[dict[str, Any]] = [
        {
            "name": str(p["name"]),
            "cost": float(p[cost_key]),
            "score": float(p[score_key]),
        }
        for p in points
    ]
    sorted_pts = sorted(
        norm_pts,
        key=lambda p: (p["cost"], -p["score"] if higher_is_better else p["score"]),
    )
    front: list[dict[str, Any]] = []
    for p in sorted_pts:
        if not front:
            front.append(p)
        else:
            best_so_far = front[-1]["score"]
            improves = p["score"] > best_so_far if higher_is_better else p["score"] < best_so_far
            if improves:
                front.append(p)
    pareto_names = [p["name"] for p in front]
    pareto_set = set(pareto_names)

    width, height = 640, 380
    left, right, top, bottom = 76, 40, 48, 56
    plot_w, plot_h = width - left - right, height - top - bottom

    x_ticks = nice_ticks(
        min(p["cost"] for p in norm_pts), max(p["cost"] for p in norm_pts), count=5
    )
    y_ticks = nice_ticks(
        min(p["score"] for p in norm_pts), max(p["score"] for p in norm_pts), count=5
    )
    x0, x1 = x_ticks[0], x_ticks[-1]
    y0, y1 = y_ticks[0], y_ticks[-1]

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in x_ticks:
        px = scale_linear(tk, x0, x1, left, left + plot_w)
        els.append(line(px, top, px, top + plot_h, cls="grid"))
        els.append(text(px, top + plot_h + 16, _fmt_tick(tk), anchor="middle", cls="tick"))
    for tk in y_ticks:
        py = scale_linear(tk, y0, y1, top + plot_h, top)
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(left - 8, py + 4, _fmt_tick(tk), anchor="end", cls="tick"))

    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))
    els.append(text(left + plot_w / 2, height - 12, cost_key, anchor="middle", cls="axis-label"))
    els.append(text(20, top + plot_h / 2, metric, anchor="middle", cls="axis-label", rotate=-90))

    front_xy = [
        (
            scale_linear(p["cost"], x0, x1, left, left + plot_w),
            scale_linear(p["score"], y0, y1, top + plot_h, top),
        )
        for p in front
    ]
    if len(front_xy) >= 2:
        els.append(polyline(front_xy, stroke=PALETTE[0], width=2.0, dash="5,3"))

    for p in norm_pts:
        px = scale_linear(p["cost"], x0, x1, left, left + plot_w)
        py = scale_linear(p["score"], y0, y1, top + plot_h, top)
        on_front = p["name"] in pareto_set
        els.append(
            circle(
                px,
                py,
                5.0 if on_front else 3.5,
                fill=PALETTE[0] if on_front else COLOR_MUTED,
                opacity=1.0 if on_front else 0.7,
            )
        )
        els.append(text(px + 6, py - 4, p["name"], cls="label" if on_front else "muted"))

    caption = (
        f"Pareto front of {metric} vs {cost_key}: {len(pareto_names)} of {len(norm_pts)} models "
        f"are non-dominated ({', '.join(pareto_names)})."
    )
    payload = {
        "cost_key": cost_key,
        "score_key": score_key,
        "metric": metric,
        "higher_is_better": higher_is_better,
        "points": norm_pts,
        "pareto": pareto_names,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def _xy_line_chart(
    series_list: list[tuple[str, list[float], list[float]]],
    *,
    x_label: str,
    y_label: str,
    title: str,
    vline_x: float | None = None,
    vline_label: str = "",
) -> str:
    width, height = 660, 380
    left, right, top, bottom = 72, 140, 48, 52
    plot_w, plot_h = width - left - right, height - top - bottom

    all_x = [x for _, xs, _ in series_list for x in xs]
    all_y = [y for _, _, ys in series_list for y in ys]
    x_ticks = nice_ticks(min(all_x), max(all_x), count=5)
    y_ticks = nice_ticks(min(all_y), max(all_y), count=5)
    x0, x1 = x_ticks[0], x_ticks[-1]
    y0, y1 = y_ticks[0], y_ticks[-1]

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in x_ticks:
        px = scale_linear(tk, x0, x1, left, left + plot_w)
        els.append(line(px, top, px, top + plot_h, cls="grid"))
        els.append(text(px, top + plot_h + 16, _fmt_tick(tk), anchor="middle", cls="tick"))
    for tk in y_ticks:
        py = scale_linear(tk, y0, y1, top + plot_h, top)
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(left - 8, py + 4, _fmt_tick(tk), anchor="end", cls="tick"))

    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))
    els.append(text(left + plot_w / 2, height - 10, x_label, anchor="middle", cls="axis-label"))
    els.append(text(20, top + plot_h / 2, y_label, anchor="middle", cls="axis-label", rotate=-90))

    if vline_x is not None:
        vx = scale_linear(vline_x, x0, x1, left, left + plot_w)
        els.append(line(vx, top, vx, top + plot_h, stroke=COLOR_WARN, width=1.6, dash="4,3"))
        els.append(text(vx + 4, top + 12, vline_label, cls="muted"))

    legend: list[str] = []
    for idx, (name, xs, ys) in enumerate(series_list):
        col = PALETTE[idx % len(PALETTE)]
        pts = [
            (
                scale_linear(x, x0, x1, left, left + plot_w),
                scale_linear(y, y0, y1, top + plot_h, top),
            )
            for x, y in zip(xs, ys, strict=True)
        ]
        if len(pts) >= 2:
            els.append(polyline(pts, stroke=col, width=2.0))
        for px, py in pts:
            els.append(circle(px, py, 3.0, fill=col))
        ly = top + 14 + idx * 18
        legend.append(line(left + plot_w + 12, ly, left + plot_w + 28, ly, stroke=col, width=2.2))
        legend.append(text(left + plot_w + 34, ly + 4, name, cls="label"))
    els.append(group(legend, cls="legend"))
    return svg_doc(width, height, els, title=title)


def learning_curves(
    curves: dict[str, list[tuple[float, float]]],
    *,
    metric: str = "val_score",
    same_epoch: int | None = None,
    title: str = "Learning curves",
) -> Figure:
    """Overlay epoch-by-epoch learning curves with an optional same-epoch comparison line."""
    if not curves:
        raise ValueError("learning_curves requires a non-empty curves mapping")
    series_list: list[tuple[str, list[float], list[float]]] = []
    payload_series: list[dict[str, Any]] = []
    for name, pts in curves.items():
        if len(pts) == 0:
            raise ValueError(f"curve {name!r} needs at least one (epoch, value) point")
        ordered = sorted((float(e), float(v)) for e, v in pts)
        xs = [e for e, _ in ordered]
        ys = [v for _, v in ordered]
        series_list.append((name, xs, ys))
        payload_series.append({"name": name, "epochs": xs, "values": ys})

    svg = _xy_line_chart(
        series_list,
        x_label="epoch",
        y_label=metric,
        title=title,
        vline_x=float(same_epoch) if same_epoch is not None else None,
        vline_label=f"epoch {same_epoch}" if same_epoch is not None else "",
    )
    best_name, _, best_ys = max(series_list, key=lambda s: s[2][-1])
    marker_note = (
        f" Same-epoch comparison marked at epoch {same_epoch}." if same_epoch is not None else ""
    )
    caption = (
        f"Learning curves for {len(series_list)} runs ({metric}); highest final value is "
        f"{best_name} ({best_ys[-1]:.4f}).{marker_note}"
    )
    payload = {"metric": metric, "same_epoch": same_epoch, "series": payload_series}
    return Figure(svg, payload, caption)


def budget_vs_score(
    series: dict[str, list[tuple[float, float]]],
    *,
    budget_unit: str = "seconds",
    metric: str = "score",
    title: str = "Budget vs score",
) -> Figure:
    """Plot score achieved against compute budget (seconds, epochs, or trials)."""
    if not series:
        raise ValueError("budget_vs_score requires a non-empty series mapping")
    series_list: list[tuple[str, list[float], list[float]]] = []
    payload_series: list[dict[str, Any]] = []
    for name, pts in series.items():
        if len(pts) == 0:
            raise ValueError(f"series {name!r} needs at least one (budget, score) point")
        ordered = sorted((float(b), float(v)) for b, v in pts)
        xs = [b for b, _ in ordered]
        ys = [v for _, v in ordered]
        series_list.append((name, xs, ys))
        payload_series.append({"name": name, "budgets": xs, "scores": ys})

    svg = _xy_line_chart(
        series_list,
        x_label=f"budget ({budget_unit})",
        y_label=metric,
        title=title,
    )
    best_name, best_xs, best_ys = max(series_list, key=lambda s: s[2][-1])
    caption = (
        f"Budget vs {metric} ({budget_unit}) across {len(series_list)} series; "
        f"best endpoint is {best_name} ({best_ys[-1]:.4f} at {best_xs[-1]:g} {budget_unit})."
    )
    payload = {"budget_unit": budget_unit, "metric": metric, "series": payload_series}
    return Figure(svg, payload, caption)
