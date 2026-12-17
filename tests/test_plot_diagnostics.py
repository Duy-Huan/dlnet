"""Tests for dlnet.toolbox.plot.diagnostics (Group 2: classification diagnostics)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

from dlnet.toolbox.plot.core import Figure
from dlnet.toolbox.plot.diagnostics import (
    calibration_curve,
    confusion_matrix,
    oa_aa_kappa,
    per_class_metrics,
    pr_curve,
    roc_curve,
)


def _check_figure(fig: Figure) -> ET.Element:
    assert isinstance(fig, Figure)
    root = ET.fromstring(fig.svg)
    assert root.tag.endswith("svg")
    lower = fig.svg.lower()
    assert "<script" not in lower
    assert not re.search(r"\bon[a-z]+\s*=", lower)
    assert "--dlnet-bg" in fig.svg
    assert fig.caption and fig.caption.isascii()
    assert isinstance(fig.data(), dict)
    return root


def test_confusion_matrix_counts_and_normalised():
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    labels = ["cat", "dog", "bird"]

    fig = confusion_matrix(y_true, y_pred, labels=labels, normalize="none")
    _check_figure(fig)
    d = fig.data()
    assert d["matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert d["display"] == [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
    assert d["total"] == 6
    assert d["labels"] == labels
    assert "6 samples" in fig.caption

    fig_true = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    _check_figure(fig_true)
    assert fig_true.data()["display"][0] == pytest.approx([2 / 3, 1 / 3, 0.0])
    assert fig_true.data()["display"][1] == pytest.approx([0.0, 0.5, 0.5])

    fig_pred = confusion_matrix(y_true, y_pred, labels=labels, normalize="pred")
    _check_figure(fig_pred)
    assert fig_pred.data()["display"][0][0] == pytest.approx(1.0)
    assert fig_pred.data()["display"][0][1] == pytest.approx(0.5)

    fig_all = confusion_matrix(y_true, y_pred, labels=labels, normalize="all")
    _check_figure(fig_all)
    assert fig_all.data()["display"][0][0] == pytest.approx(2 / 6)

    # Perfect predictions (no off-diagonal error) + zero-support class normalization
    fig_perf = confusion_matrix(
        [0, 0, 1, 1], [0, 0, 1, 1], labels=["a", "b", "c"], normalize="true"
    )
    _check_figure(fig_perf)
    assert fig_perf.data()["display"][2] == [0.0, 0.0, 0.0]
    assert "no misclassifications" in fig_perf.caption.lower()

    # Zero-predicted column normalization
    fig_zpred = confusion_matrix([0, 1], [0, 0], labels=["a", "b"], normalize="pred")
    _check_figure(fig_zpred)
    assert fig_zpred.data()["display"][0][1] == 0.0

    # Default integer labels when labels=None
    fig_auto = confusion_matrix([0, 1], [0, 1])
    _check_figure(fig_auto)
    assert fig_auto.data()["labels"] == ["0", "1"]

    with pytest.raises(ValueError, match="same non-zero length"):
        confusion_matrix([], [])
    with pytest.raises(ValueError, match="same non-zero length"):
        confusion_matrix([0, 1], [0])
    with pytest.raises(ValueError, match="normalize"):
        confusion_matrix([0, 1], [0, 1], normalize="bad")


def test_per_class_metrics_hand_computed():
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    labels = ["cat", "dog", "bird"]

    fig = per_class_metrics(y_true, y_pred, labels=labels)
    _check_figure(fig)
    d = fig.data()
    by_lbl = {c["label"]: c for c in d["classes"]}
    assert by_lbl["cat"]["precision"] == pytest.approx(1.0)
    assert by_lbl["cat"]["recall"] == pytest.approx(2 / 3)
    assert by_lbl["cat"]["f1"] == pytest.approx(0.8)
    assert by_lbl["cat"]["support"] == 3
    assert by_lbl["dog"]["precision"] == pytest.approx(0.5)
    assert by_lbl["dog"]["recall"] == pytest.approx(0.5)
    assert by_lbl["dog"]["f1"] == pytest.approx(0.5)
    assert by_lbl["bird"]["precision"] == pytest.approx(0.5)
    assert by_lbl["bird"]["recall"] == pytest.approx(1.0)
    assert by_lbl["bird"]["f1"] == pytest.approx(2 / 3)
    assert d["macro"]["precision"] == pytest.approx(2 / 3)
    assert d["macro"]["recall"] == pytest.approx(13 / 18)
    assert d["macro"]["f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)

    # Zero TP / FP / FN edge case
    fig_z = per_class_metrics([0, 0], [0, 0], labels=["a", "b"])
    _check_figure(fig_z)
    assert fig_z.data()["classes"][1]["f1"] == 0.0


def test_oa_aa_kappa_hand_computed():
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    fig = oa_aa_kappa(y_true, y_pred, labels=["c0", "c1", "c2"])
    _check_figure(fig)
    d = fig.data()
    assert d["oa"] == pytest.approx(4 / 6)
    assert d["aa"] == pytest.approx(13 / 18)
    assert d["kappa"] == pytest.approx(0.5)
    assert d["total"] == 6
    assert "imbalance" in fig.caption.lower() or "gap" in fig.caption.lower()

    # Degenerate single-class perfect agreement (1 - p_e == 0, p_o == 1 -> kappa = 1.0)
    fig_one = oa_aa_kappa([0, 0, 0], [0, 0, 0], labels=["only"])
    _check_figure(fig_one)
    assert fig_one.data()["kappa"] == pytest.approx(1.0)
    assert fig_one.data()["oa"] == pytest.approx(1.0)
    assert fig_one.data()["aa"] == pytest.approx(1.0)

    # Zero-support class excluded from AA denominator
    fig_gap = oa_aa_kappa([0, 0, 1, 1], [0, 0, 1, 1], labels=["a", "b", "empty"])
    _check_figure(fig_gap)
    assert fig_gap.data()["aa"] == pytest.approx(1.0)


def test_roc_curve_hand_computed():
    y_true = [0, 0, 1, 1]
    y_score = [
        [0.90, 0.10],
        [0.60, 0.40],
        [0.65, 0.35],
        [0.20, 0.80],
    ]
    fig = roc_curve(y_true, y_score, labels=["neg", "pos"])
    _check_figure(fig)
    d = fig.data()
    assert len(d["classes"]) == 2
    assert d["classes"][0]["auc"] == pytest.approx(0.75)
    assert d["classes"][1]["auc"] == pytest.approx(0.75)
    assert d["macro"]["auc"] == pytest.approx(0.75)
    assert "0.75" in fig.caption

    # 1D binary probability shortcut
    fig_1d = roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    _check_figure(fig_1d)
    assert fig_1d.data()["macro"]["auc"] == pytest.approx(0.75)

    # 3-class OvR with perfect separation
    fig_3 = roc_curve(
        [0, 1, 2, 0, 1, 2],
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ],
    )
    _check_figure(fig_3)
    assert fig_3.data()["macro"]["auc"] == pytest.approx(1.0)

    # Degenerate class with no positives/negatives
    fig_deg = roc_curve([0, 0], [[0.8, 0.2], [0.6, 0.4]])
    _check_figure(fig_deg)
    assert fig_deg.data()["classes"][0]["auc"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="same non-zero length"):
        roc_curve([], [])
    with pytest.raises(ValueError, match="same non-zero length"):
        roc_curve([0, 1], [0.5])


def test_pr_curve_hand_computed():
    y_true = [0, 0, 1, 1]
    y_score = [
        [0.90, 0.10],
        [0.60, 0.40],
        [0.65, 0.35],
        [0.20, 0.80],
    ]
    fig = pr_curve(y_true, y_score, labels=["neg", "pos"])
    _check_figure(fig)
    d = fig.data()
    assert d["classes"][1]["ap"] == pytest.approx(5 / 6)
    assert d["classes"][0]["ap"] == pytest.approx(5 / 6)
    assert d["macro"]["ap"] == pytest.approx(5 / 6)

    # 1D binary probability shortcut
    fig_1d = pr_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    _check_figure(fig_1d)
    assert fig_1d.data()["macro"]["ap"] == pytest.approx(5 / 6)

    # Tied scores in binary PR
    fig_tie = pr_curve([0, 1, 0, 1], [0.5, 0.5, 0.2, 0.8])
    _check_figure(fig_tie)
    assert fig_tie.data()["macro"]["ap"] > 0.0

    # Class with zero positives
    fig_z = pr_curve([0, 0], [[0.8, 0.2], [0.7, 0.3]])
    _check_figure(fig_z)
    assert fig_z.data()["classes"][1]["ap"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="same non-zero length"):
        pr_curve([], [])


def test_calibration_curve_and_ece_hand_computed():
    # Guo et al. (2017) Eq. 3, 2 bins: [0, 0.5] and (0.5, 1.0]
    y_true = [0, 1, 1, 1]
    y_prob = [0.2, 0.4, 0.8, 0.9]
    fig = calibration_curve(y_true, y_prob, n_bins=2)
    _check_figure(fig)
    d = fig.data()
    assert d["ece"] == pytest.approx(0.175)
    assert d["n_bins"] == 2
    assert d["total"] == 4
    assert d["bins"][0]["count"] == 2
    assert d["bins"][0]["accuracy"] == pytest.approx(0.5)
    assert d["bins"][0]["confidence"] == pytest.approx(0.3)
    assert d["bins"][1]["accuracy"] == pytest.approx(1.0)
    assert d["bins"][1]["confidence"] == pytest.approx(0.85)
    assert "0.175" in fig.caption

    # Multiclass 2D probabilities + empty bins + boundary values 0.0 / 1.0
    fig_mc = calibration_curve(
        [0, 1, 2],
        [[1.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.8, 0.1, 0.1]],
        n_bins=5,
    )
    _check_figure(fig_mc)
    assert fig_mc.data()["total"] == 3
    assert fig_mc.data()["ece"] >= 0.0

    # Single populated bin (len(curve_pts) == 1)
    fig_one_bin = calibration_curve([1, 1], [0.85, 0.90], n_bins=5)
    _check_figure(fig_one_bin)
    assert fig_one_bin.data()["ece"] == pytest.approx(0.125)

    with pytest.raises(ValueError, match="same non-zero length"):
        calibration_curve([], [])
    with pytest.raises(ValueError, match="n_bins"):
        calibration_curve([0, 1], [0.2, 0.8], n_bins=0)
