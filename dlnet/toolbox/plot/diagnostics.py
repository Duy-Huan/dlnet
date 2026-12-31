"""Group 2: Classification diagnostic figures (SVG-first, stdlib only).

Functions:
- :func:`confusion_matrix`: counts or normalised confusion matrix heatmap.
- :func:`per_class_metrics`: grouped per-class precision, recall, and F1 bars.
- :func:`oa_aa_kappa`: Overall Accuracy, Average Accuracy, and Cohen's Kappa summary
  (Cohen 1960; Congalton 1991).
- :func:`roc_curve`: one-vs-rest and macro-averaged ROC curves with trapezoidal AUC (Fawcett 2006).
- :func:`pr_curve`: one-vs-rest and macro-averaged Precision-Recall curves with Average Precision
  (Davis & Goadrich 2006).
- :func:`calibration_curve`: reliability diagram and Expected Calibration Error
  (Guo et al. 2017, ICML 2017, Eq. 3).
"""

from __future__ import annotations

import numbers
from bisect import bisect_left, bisect_right
from typing import Any

from .core import (
    COLOR_MUTED,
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
    text_ends,
)


def _build_confusion(
    y_true: list[int], y_pred: list[int], labels: list[str] | None = None
) -> tuple[list[list[int]], list[str]]:
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same non-zero length")
    if labels is not None:
        k = len(labels)
        names = [str(lb) for lb in labels]
    else:
        k = int(max(max(y_true), max(y_pred))) + 1
        names = [str(i) for i in range(k)]
    mat = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred, strict=True):
        mat[int(t)][int(p)] += 1
    return mat, names


def _seq_blue(frac: float) -> str:
    """Colour-blind-safe sequential blue ramp from white (#f8fafc) to Okabe-Ito blue (#0072B2)."""
    f = max(0.0, min(1.0, frac))
    r = round(248 + (0 - 248) * f)
    g = round(250 + (114 - 250) * f)
    b = round(252 + (178 - 252) * f)
    return f"#{r:02x}{g:02x}{b:02x}"


def confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    *,
    labels: list[str] | None = None,
    normalize: str = "none",
    title: str = "Confusion matrix",
) -> Figure:
    """Confusion matrix heatmap (counts or normalised by true row, pred col, or all)."""
    if normalize not in ("none", "true", "pred", "all"):
        raise ValueError("normalize must be one of 'none', 'true', 'pred', 'all'")
    mat, names = _build_confusion(y_true, y_pred, labels)
    k = len(names)
    total = sum(sum(row) for row in mat)

    display: list[list[float]] = []
    if normalize == "none":
        display = [[float(v) for v in row] for row in mat]
    elif normalize == "true":
        for row in mat:
            rs = sum(row)
            display.append([v / rs if rs > 0 else 0.0 for v in row])
    elif normalize == "pred":
        col_sums = [sum(mat[r][c] for r in range(k)) for c in range(k)]
        for r in range(k):
            display.append([mat[r][c] / col_sums[c] if col_sums[c] > 0 else 0.0 for c in range(k)])
    else:
        display = [[v / total for v in row] for row in mat]

    vmax = max(max(row) for row in display) or 1.0
    cell = 52
    left, right, top, bottom = 90, 40, 56, 70
    width = left + right + k * cell
    height = top + bottom + k * cell

    els: list[str] = [text(left, 26, title, cls="title")]
    names_x = [text(left - 8, 0, name, anchor="end", cls="label") for name in names]
    true_x = min(20.0, min(text_ends("".join(names_x)))[0] - 12)  # left of the longest name
    for r in range(k):
        els.append(
            text(left - 8, top + r * cell + cell / 2 + 4, names[r], anchor="end", cls="label")
        )
        for c in range(k):
            val = display[r][c]
            frac = val / vmax
            x = left + c * cell
            y = top + r * cell
            els.append(rect(x, y, cell, cell, fill=_seq_blue(frac), stroke="var(--dlnet-grid)"))
            txt = f"{mat[r][c]}" if normalize == "none" else f"{val:.2f}"
            fg = "#ffffff" if frac > 0.55 else "#111827"
            els.append(text(x + cell / 2, y + cell / 2 + 4, txt, anchor="middle", size=11, fill=fg))
    for c in range(k):
        els.append(
            text(
                left + c * cell + cell / 2,
                top + k * cell + 18,
                names[c],
                anchor="middle",
                cls="label",
            )
        )
    els.append(
        text(left + k * cell / 2, height - 14, "Predicted label", anchor="middle", cls="axis-label")
    )
    els.append(
        text(
            true_x, top + k * cell / 2, "True label", anchor="middle", cls="axis-label", rotate=-90
        )
    )

    correct = sum(mat[i][i] for i in range(k))
    oa = correct / total
    worst_err = 0
    worst_pair = ("", "")
    for r in range(k):
        for c in range(k):
            if r != c and mat[r][c] > worst_err:
                worst_err = mat[r][c]
                worst_pair = (names[r], names[c])
    err_note = (
        f" Most frequent confusion: {worst_pair[0]} -> {worst_pair[1]} ({worst_err})."
        if worst_err > 0
        else " No misclassifications observed."
    )
    caption = (
        f"Confusion matrix over {total} samples ({k} classes, normalize={normalize}): "
        f"overall accuracy {oa:.4f}.{err_note}"
    )
    payload = {
        "labels": names,
        "normalize": normalize,
        "total": total,
        "matrix": mat,
        "display": display,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def per_class_metrics(
    y_true: list[int],
    y_pred: list[int],
    *,
    labels: list[str] | None = None,
    title: str = "Per-class precision, recall, and F1",
) -> Figure:
    """Grouped bar chart of per-class precision, recall, and F1 score."""
    mat, names = _build_confusion(y_true, y_pred, labels)
    k = len(names)
    rows: list[dict[str, Any]] = []
    for c in range(k):
        tp = mat[c][c]
        fp = sum(mat[r][c] for r in range(k) if r != c)
        fn = sum(mat[c][j] for j in range(k) if j != c)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "label": names[c],
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": support,
            }
        )

    macro = {
        "precision": sum(r["precision"] for r in rows) / k,
        "recall": sum(r["recall"] for r in rows) / k,
        "f1": sum(r["f1"] for r in rows) / k,
    }

    left, right, top, bottom = 64, 120, 48, 56
    group_w = 72
    plot_w = max(280, k * group_w)
    width = left + right + plot_w
    height = 340
    plot_h = height - top - bottom

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in nice_ticks(0.0, 1.0, count=5):
        py = scale_linear(tk, 0.0, 1.0, top + plot_h, top)
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(left - 8, py + 4, f"{tk:.2f}", anchor="end", cls="tick"))
    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))

    metrics_spec = (("precision", PALETTE[0]), ("recall", PALETTE[1]), ("f1", PALETTE[2]))
    bar_w = 16.0
    for i, r in enumerate(rows):
        gx = left + i * (plot_w / k) + (plot_w / k - 3 * bar_w) / 2
        for j, (key, col) in enumerate(metrics_spec):
            val = float(r[key])
            py = scale_linear(val, 0.0, 1.0, top + plot_h, top)
            els.append(rect(gx + j * bar_w, py, bar_w - 2, top + plot_h - py, fill=col, rx=1))
        els.append(
            text(gx + 1.5 * bar_w, top + plot_h + 18, r["label"], anchor="middle", cls="label")
        )

    legend: list[str] = []
    for j, (key, col) in enumerate(metrics_spec):
        ly = top + 14 + j * 20
        legend.append(rect(left + plot_w + 14, ly - 8, 12, 12, fill=col, rx=2))
        legend.append(text(left + plot_w + 32, ly + 2, key.capitalize(), cls="label"))
    els.append(group(legend, cls="legend"))

    best = max(rows, key=lambda r: r["f1"])
    worst = min(rows, key=lambda r: r["f1"])
    caption = (
        f"Per-class metrics across {k} classes: macro precision {macro['precision']:.4f}, "
        f"recall {macro['recall']:.4f}, F1 {macro['f1']:.4f} "
        f"(highest F1: {best['label']} {best['f1']:.4f}; lowest F1: {worst['label']} {worst['f1']:.4f})."
    )
    payload = {"classes": rows, "macro": macro}
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def oa_aa_kappa(
    y_true: list[int],
    y_pred: list[int],
    *,
    labels: list[str] | None = None,
    title: str = "Classification summary: OA, AA, and Cohen's kappa",
) -> Figure:
    """Summary chart of Overall Accuracy (OA), Average Accuracy (AA), and Cohen's Kappa.

    References:
        - Cohen, J. (1960). "A Coefficient of Agreement for Nominal Scales."
          Educational and Psychological Measurement, 20(1), 37-46.
        - Congalton, R. G. (1991). "A review of assessing the accuracy of classifications
          of remotely sensed data." Remote Sensing of Environment, 37(1), 35-46.
    """
    mat, names = _build_confusion(y_true, y_pred, labels)
    k = len(names)
    total = sum(sum(row) for row in mat)
    correct = sum(mat[i][i] for i in range(k))
    oa = correct / total

    per_class_acc: list[float | None] = []
    valid_recalls: list[float] = []
    for c in range(k):
        rs = sum(mat[c])
        if rs > 0:
            acc = mat[c][c] / rs
            per_class_acc.append(acc)
            valid_recalls.append(acc)
        else:
            per_class_acc.append(None)
    aa = sum(valid_recalls) / len(valid_recalls)

    row_sums = [sum(mat[r]) for r in range(k)]
    col_sums = [sum(mat[r][c] for r in range(k)) for c in range(k)]
    p_e = sum(row_sums[c] * col_sums[c] for c in range(k)) / (total * total)
    denom = 1.0 - p_e
    kappa = 1.0 if denom == 0.0 else (oa - p_e) / denom

    width = 620
    left, right, top = 140, 80, 48
    plot_w = width - left - right
    bar_rows = [
        ("Overall Accuracy (OA)", oa, PALETTE[0]),
        ("Average Accuracy (AA)", aa, PALETTE[2]),
        ("Cohen's Kappa", max(0.0, kappa), PALETTE[3]),
    ]
    height = top + len(bar_rows) * 34 + k * 24 + 54

    els: list[str] = [text(20, 26, title, cls="title")]
    for i, (lbl, val, col) in enumerate(bar_rows):
        cy = top + i * 34 + 14
        els.append(text(left - 8, cy + 4, lbl, anchor="end", cls="label"))
        els.append(rect(left, cy - 9, plot_w, 18, fill="var(--dlnet-panel)", rx=2))
        els.append(rect(left, cy - 9, plot_w * min(1.0, val), 18, fill=col, rx=2))
        shown = kappa if i == 2 else val
        els.append(text(left + plot_w + 8, cy + 4, f"{shown:.4f}", cls="label"))

    sub_top = top + len(bar_rows) * 34 + 18
    els.append(text(20, sub_top, "Per-class accuracy (recall)", cls="axis-label"))
    for i, (nm, c_acc) in enumerate(zip(names, per_class_acc, strict=True)):
        cy = sub_top + 18 + i * 24
        els.append(text(left - 8, cy + 4, nm, anchor="end", cls="muted"))
        els.append(rect(left, cy - 6, plot_w, 12, fill="var(--dlnet-panel)", rx=2))
        if c_acc is not None:
            els.append(rect(left, cy - 6, plot_w * c_acc, 12, fill=PALETTE[5], rx=2))
            els.append(text(left + plot_w + 8, cy + 4, f"{c_acc:.4f}", cls="muted"))
        else:
            els.append(text(left + plot_w + 8, cy + 4, "n/a", cls="muted"))

    gap_note = (
        f" OA-AA gap of {abs(oa - aa):.4f} indicates class imbalance effects."
        if abs(oa - aa) > 0.05
        else ""
    )
    caption = (
        f"Classification summary over {total} samples ({k} classes): OA={oa:.4f}, "
        f"AA={aa:.4f}, kappa={kappa:.4f}.{gap_note}"
    )
    payload = {
        "labels": names,
        "total": total,
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "per_class_accuracy": per_class_acc,
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def _normalize_scores_2d(
    y_true: list[int], y_score: list[Any], labels: list[str] | None
) -> tuple[list[list[float]], list[str]]:
    if len(y_true) == 0 or len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same non-zero length")
    if isinstance(y_score[0], numbers.Real):
        probs = [[1.0 - float(p), float(p)] for p in y_score]
    else:
        probs = [[float(x) for x in row] for row in y_score]
    k = len(probs[0])
    names = [str(lb) for lb in labels] if labels is not None else [str(i) for i in range(k)]
    return probs, names


def _binary_roc(y_bin: list[int], scores: list[float]) -> tuple[list[float], list[float], float]:
    n_pos = sum(y_bin)
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    fprs, tprs = [0.0], [0.0]
    tp = fp = 0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for idx in range(i, j + 1):
            if y_bin[order[idx]] == 1:
                tp += 1
            else:
                fp += 1
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
        i = j + 1
    auc = sum(
        0.5 * (fprs[idx] - fprs[idx - 1]) * (tprs[idx] + tprs[idx - 1])
        for idx in range(1, len(fprs))
    )
    return fprs, tprs, auc


def _interp_side(x: float, xs: list[float], ys: list[float], *, right: bool) -> float:
    """Evaluate a piecewise-linear curve with possible vertical jumps at ``x``."""
    idx = bisect_right(xs, x) - 1 if right else bisect_left(xs, x)
    if xs[idx] == x:
        return ys[idx]
    lo = idx if right else idx - 1
    hi = lo + 1
    return ys[lo] + (x - xs[lo]) / (xs[hi] - xs[lo]) * (ys[hi] - ys[lo])


def _macro_curve(
    xs_list: list[list[float]], ys_list: list[list[float]]
) -> tuple[list[float], list[float]]:
    """Average piecewise-linear/step curves exactly at the union of all x breakpoints."""
    k = len(xs_list)
    grid = sorted({x for xs in xs_list for x in xs})
    out_x: list[float] = []
    out_y: list[float] = []
    for x in grid:
        y_l = (
            sum(
                _interp_side(x, xs, ys, right=False)
                for xs, ys in zip(xs_list, ys_list, strict=True)
            )
            / k
        )
        y_r = (
            sum(
                _interp_side(x, xs, ys, right=True) for xs, ys in zip(xs_list, ys_list, strict=True)
            )
            / k
        )
        out_x.append(x)
        out_y.append(y_l)
        if abs(y_r - y_l) > 1e-12:
            out_x.append(x)
            out_y.append(y_r)
    return out_x, out_y


def roc_curve(
    y_true: list[int],
    y_score: list[Any],
    *,
    labels: list[str] | None = None,
    title: str = "ROC curve (one-vs-rest, macro)",
) -> Figure:
    """One-vs-rest and macro-averaged ROC curves with trapezoidal AUC (Fawcett 2006).

    Reference:
        Fawcett, T. (2006). "An introduction to ROC analysis."
        Pattern Recognition Letters, 27(8), 861-874.
    """
    probs, names = _normalize_scores_2d(y_true, y_score, labels)
    k = len(names)
    class_curves: list[dict[str, Any]] = []
    for c in range(k):
        y_bin = [1 if int(y) == c else 0 for y in y_true]
        scores_c = [row[c] for row in probs]
        fpr, tpr, auc = _binary_roc(y_bin, scores_c)
        class_curves.append({"label": names[c], "fpr": fpr, "tpr": tpr, "auc": auc})

    macro_fpr, macro_tpr = _macro_curve(
        [cc["fpr"] for cc in class_curves], [cc["tpr"] for cc in class_curves]
    )
    macro_auc = sum(
        0.5 * (macro_fpr[i] - macro_fpr[i - 1]) * (macro_tpr[i] + macro_tpr[i - 1])
        for i in range(1, len(macro_fpr))
    )

    width, height = 640, 400
    left, right, top, bottom = 68, 170, 48, 52
    plot_w, plot_h = width - left - right, height - top - bottom

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = scale_linear(tk, 0.0, 1.0, left, left + plot_w)
        py = scale_linear(tk, 0.0, 1.0, top + plot_h, top)
        els.append(line(px, top, px, top + plot_h, cls="grid"))
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(px, top + plot_h + 16, f"{tk:.2f}", anchor="middle", cls="tick"))
        els.append(text(left - 8, py + 4, f"{tk:.2f}", anchor="end", cls="tick"))
    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))
    els.append(
        line(left, top + plot_h, left + plot_w, top, stroke=COLOR_MUTED, width=1.2, dash="4,4")
    )
    els.append(
        text(
            left + plot_w / 2, height - 10, "False Positive Rate", anchor="middle", cls="axis-label"
        )
    )
    els.append(
        text(
            20,
            top + plot_h / 2,
            "True Positive Rate",
            anchor="middle",
            cls="axis-label",
            rotate=-90,
        )
    )

    legend: list[str] = []
    for idx, cc in enumerate(class_curves):
        col = PALETTE[idx % len(PALETTE)]
        pts = [
            (
                scale_linear(x, 0.0, 1.0, left, left + plot_w),
                scale_linear(y, 0.0, 1.0, top + plot_h, top),
            )
            for x, y in zip(cc["fpr"], cc["tpr"], strict=True)
        ]
        els.append(polyline(pts, stroke=col, width=1.6))
        ly = top + 14 + idx * 18
        legend.append(line(left + plot_w + 12, ly, left + plot_w + 26, ly, stroke=col, width=2.0))
        legend.append(
            text(left + plot_w + 32, ly + 4, f"{cc['label']} ({cc['auc']:.3f})", cls="label")
        )

    m_pts = [
        (
            scale_linear(x, 0.0, 1.0, left, left + plot_w),
            scale_linear(y, 0.0, 1.0, top + plot_h, top),
        )
        for x, y in zip(macro_fpr, macro_tpr, strict=True)
    ]
    els.append(polyline(m_pts, stroke="var(--dlnet-fg)", width=2.4, dash="6,3"))
    m_ly = top + 14 + k * 18
    legend.append(
        line(
            left + plot_w + 12,
            m_ly,
            left + plot_w + 26,
            m_ly,
            stroke="var(--dlnet-fg)",
            width=2.4,
            dash="4,2",
        )
    )
    legend.append(text(left + plot_w + 32, m_ly + 4, f"macro ({macro_auc:.3f})", cls="label"))
    els.append(group(legend, cls="legend"))

    best = max(class_curves, key=lambda c: c["auc"])
    worst = min(class_curves, key=lambda c: c["auc"])
    caption = (
        f"One-vs-rest ROC across {k} classes: macro AUC={macro_auc:.4f} "
        f"(highest: {best['label']} {best['auc']:.4f}; lowest: {worst['label']} {worst['auc']:.4f})."
    )
    payload = {
        "classes": class_curves,
        "macro": {"fpr": macro_fpr, "tpr": macro_tpr, "auc": macro_auc},
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def _binary_pr(y_bin: list[int], scores: list[float]) -> tuple[list[float], list[float], float]:
    n_pos = sum(y_bin)
    if n_pos == 0:
        return [0.0, 1.0], [0.0, 0.0], 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    recalls, precisions = [0.0], [1.0]
    tp = fp = 0
    ap = 0.0
    prev_r = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for idx in range(i, j + 1):
            if y_bin[order[idx]] == 1:
                tp += 1
            else:
                fp += 1
        rec = tp / n_pos
        prec = tp / (tp + fp)
        ap += (rec - prev_r) * prec
        recalls.append(rec)
        precisions.append(prec)
        prev_r = rec
        i = j + 1
    return recalls, precisions, ap


def pr_curve(
    y_true: list[int],
    y_score: list[Any],
    *,
    labels: list[str] | None = None,
    title: str = "Precision-Recall curve (one-vs-rest, macro)",
) -> Figure:
    """One-vs-rest and macro-averaged Precision-Recall curves with Average Precision.

    Reference:
        Davis, J., & Goadrich, M. (2006). "The relationship between Precision-Recall and ROC curves."
        Proceedings of the 23rd International Conference on Machine Learning (ICML 2006), 233-240.
    """
    probs, names = _normalize_scores_2d(y_true, y_score, labels)
    k = len(names)
    class_curves: list[dict[str, Any]] = []
    for c in range(k):
        y_bin = [1 if int(y) == c else 0 for y in y_true]
        scores_c = [row[c] for row in probs]
        rec, prec, ap = _binary_pr(y_bin, scores_c)
        class_curves.append({"label": names[c], "recall": rec, "precision": prec, "ap": ap})

    macro_rec, macro_prec = _macro_curve(
        [cc["recall"] for cc in class_curves], [cc["precision"] for cc in class_curves]
    )
    macro_ap = sum(cc["ap"] for cc in class_curves) / k

    width, height = 640, 400
    left, right, top, bottom = 68, 170, 48, 52
    plot_w, plot_h = width - left - right, height - top - bottom

    els: list[str] = [text(left, 26, title, cls="title")]
    for tk in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = scale_linear(tk, 0.0, 1.0, left, left + plot_w)
        py = scale_linear(tk, 0.0, 1.0, top + plot_h, top)
        els.append(line(px, top, px, top + plot_h, cls="grid"))
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(px, top + plot_h + 16, f"{tk:.2f}", anchor="middle", cls="tick"))
        els.append(text(left - 8, py + 4, f"{tk:.2f}", anchor="end", cls="tick"))
    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))
    els.append(text(left + plot_w / 2, height - 10, "Recall", anchor="middle", cls="axis-label"))
    els.append(
        text(20, top + plot_h / 2, "Precision", anchor="middle", cls="axis-label", rotate=-90)
    )

    legend: list[str] = []
    for idx, cc in enumerate(class_curves):
        col = PALETTE[idx % len(PALETTE)]
        pts = [
            (
                scale_linear(r, 0.0, 1.0, left, left + plot_w),
                scale_linear(p, 0.0, 1.0, top + plot_h, top),
            )
            for r, p in zip(cc["recall"], cc["precision"], strict=True)
        ]
        els.append(polyline(pts, stroke=col, width=1.6))
        ly = top + 14 + idx * 18
        legend.append(line(left + plot_w + 12, ly, left + plot_w + 26, ly, stroke=col, width=2.0))
        legend.append(
            text(left + plot_w + 32, ly + 4, f"{cc['label']} ({cc['ap']:.3f})", cls="label")
        )

    m_pts = [
        (
            scale_linear(r, 0.0, 1.0, left, left + plot_w),
            scale_linear(p, 0.0, 1.0, top + plot_h, top),
        )
        for r, p in zip(macro_rec, macro_prec, strict=True)
    ]
    els.append(polyline(m_pts, stroke="var(--dlnet-fg)", width=2.4, dash="6,3"))
    m_ly = top + 14 + k * 18
    legend.append(
        line(
            left + plot_w + 12,
            m_ly,
            left + plot_w + 26,
            m_ly,
            stroke="var(--dlnet-fg)",
            width=2.4,
            dash="4,2",
        )
    )
    legend.append(text(left + plot_w + 32, m_ly + 4, f"macro ({macro_ap:.3f})", cls="label"))
    els.append(group(legend, cls="legend"))

    best = max(class_curves, key=lambda c: c["ap"])
    worst = min(class_curves, key=lambda c: c["ap"])
    caption = (
        f"One-vs-rest Precision-Recall across {k} classes: macro AP={macro_ap:.4f} "
        f"(highest: {best['label']} {best['ap']:.4f}; lowest: {worst['label']} {worst['ap']:.4f})."
    )
    payload = {
        "classes": class_curves,
        "macro": {"recall": macro_rec, "precision": macro_prec, "ap": macro_ap},
    }
    return Figure(svg_doc(width, height, els, title=title), payload, caption)


def calibration_curve(
    y_true: list[int],
    y_prob: list[Any],
    *,
    n_bins: int = 10,
    title: str = "Calibration curve (reliability diagram)",
) -> Figure:
    """Reliability diagram and Expected Calibration Error (Guo et al. 2017, Eq. 3).

    Reference:
        Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
        "On Calibration of Modern Neural Networks." ICML 2017, PMLR 70:1321-1330, Eq. 3.
    """
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same non-zero length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    confs: list[float] = []
    corrects: list[float] = []
    if isinstance(y_prob[0], numbers.Real):
        for yt, p in zip(y_true, y_prob, strict=True):
            confs.append(float(p))
            corrects.append(1.0 if int(yt) == 1 else 0.0)
    else:
        for yt, row in zip(y_true, y_prob, strict=True):
            vals = [float(x) for x in row]
            pred = max(range(len(vals)), key=lambda i: vals[i])
            confs.append(vals[pred])
            corrects.append(1.0 if pred == int(yt) else 0.0)

    total = len(confs)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for m in range(n_bins):
        lo = m / n_bins
        hi = (m + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if m == 0 else lo < c <= hi)]
        cnt = len(idxs)
        if cnt > 0:
            acc = sum(corrects[i] for i in idxs) / cnt
            conf = sum(confs[i] for i in idxs) / cnt
            ece += (cnt / total) * abs(acc - conf)
            bins.append(
                {
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": cnt,
                    "accuracy": acc,
                    "confidence": conf,
                }
            )
        else:
            bins.append(
                {
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": 0,
                    "accuracy": None,
                    "confidence": None,
                }
            )

    width, height = 560, 420
    left, right, top, bottom = 68, 40, 48, 52
    plot_w, plot_h = width - left - right, height - top - bottom

    els: list[str] = [text(left, 26, f"{title} (ECE={ece:.4f})", cls="title")]
    for tk in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = scale_linear(tk, 0.0, 1.0, left, left + plot_w)
        py = scale_linear(tk, 0.0, 1.0, top + plot_h, top)
        els.append(line(px, top, px, top + plot_h, cls="grid"))
        els.append(line(left, py, left + plot_w, py, cls="grid"))
        els.append(text(px, top + plot_h + 16, f"{tk:.2f}", anchor="middle", cls="tick"))
        els.append(text(left - 8, py + 4, f"{tk:.2f}", anchor="end", cls="tick"))
    els.append(line(left, top, left, top + plot_h, cls="axis"))
    els.append(line(left, top + plot_h, left + plot_w, top + plot_h, cls="axis"))
    els.append(
        line(left, top + plot_h, left + plot_w, top, stroke=COLOR_MUTED, width=1.4, dash="4,4")
    )
    els.append(
        text(
            left + plot_w / 2,
            height - 10,
            "Mean predicted confidence",
            anchor="middle",
            cls="axis-label",
        )
    )
    els.append(
        text(
            20,
            top + plot_h / 2,
            "Empirical accuracy",
            anchor="middle",
            cls="axis-label",
            rotate=-90,
        )
    )

    # Draw bin density bars along bottom and reliability curve points
    max_cnt = max(b["count"] for b in bins) or 1
    curve_pts: list[tuple[float, float]] = []
    for b in bins:
        bx0 = scale_linear(b["bin_low"], 0.0, 1.0, left, left + plot_w)
        bx1 = scale_linear(b["bin_high"], 0.0, 1.0, left, left + plot_w)
        bh = (b["count"] / max_cnt) * (plot_h * 0.22)
        if b["count"] > 0:
            els.append(
                rect(bx0 + 1, top + plot_h - bh, bx1 - bx0 - 2, bh, fill=PALETTE[5], opacity=0.35)
            )
            px = scale_linear(b["confidence"], 0.0, 1.0, left, left + plot_w)
            py = scale_linear(b["accuracy"], 0.0, 1.0, top + plot_h, top)
            curve_pts.append((px, py))

    if len(curve_pts) >= 2:
        els.append(polyline(curve_pts, stroke=PALETTE[0], width=2.2))
    for px, py in curve_pts:
        els.append(circle(px, py, 4.0, fill=PALETTE[0]))

    caption = f"Calibration curve over {total} samples ({n_bins} bins): ECE={ece:.4f}."
    payload = {"ece": ece, "n_bins": n_bins, "total": total, "bins": bins}
    return Figure(svg_doc(width, height, els, title=title), payload, caption)
