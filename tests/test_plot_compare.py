"""Tests for dlnet.toolbox.plot.compare (Group 1: design comparison plots)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

from dlnet import stats
from dlnet.toolbox.plot.compare import (
    budget_vs_score,
    cd_diagram,
    learning_curves,
    paired_difference,
    pareto_front,
    ranking_bars,
    seed_variance,
    verdict_strip,
)
from dlnet.toolbox.plot.core import Figure


def _check_figure(fig: Figure) -> ET.Element:
    assert isinstance(fig, Figure)
    root = ET.fromstring(fig.svg)
    assert root.tag.endswith("svg")
    lower = fig.svg.lower()
    assert "<script" not in lower
    assert not re.search(r"\bon[a-z]+\s*=", lower)
    assert "--dlnet-bg" in fig.svg
    assert fig.caption and isinstance(fig.caption, str)
    assert fig.caption.isascii()
    assert isinstance(fig.data(), dict)
    return root


def test_ranking_bars_from_scores_and_summary():
    rows = [
        {"name": "model_b", "scores": [0.70, 0.72, 0.71]},
        {"name": "model_a", "scores": [0.82, 0.84, 0.83]},
        {"name": "model_c", "scores": [0.65]},
    ]
    fig = ranking_bars(rows, metric="accuracy")
    _check_figure(fig)
    data = fig.data()
    assert [e["name"] for e in data["entries"]] == ["model_a", "model_b", "model_c"]
    assert data["entries"][0]["mean"] == pytest.approx(0.83)
    assert data["entries"][0]["n_seeds"] == 3
    assert data["entries"][0]["ci_high"] > data["entries"][0]["mean"]
    assert data["entries"][2]["n_seeds"] == 1
    assert "single-seed" in fig.caption.lower() or "1 seed" in fig.caption.lower()

    # Lower is better (e.g. RMSE) + summary rows from leaderboard.json
    summary = [
        {"name": "net1", "val_mean": 0.42, "val_noise": 0.03, "n_runs": 3},
        {"name": "net2", "val_mean": 0.31, "val_noise": 0.02, "n_runs": 3},
    ]
    fig2 = ranking_bars(summary, metric="rmse", higher_is_better=False)
    _check_figure(fig2)
    assert [e["name"] for e in fig2.data()["entries"]] == ["net2", "net1"]
    assert fig2.data()["entries"][0]["ci_low"] == pytest.approx(0.29)
    assert fig2.data()["entries"][0]["ci_high"] == pytest.approx(0.33)

    with pytest.raises(ValueError, match="empty"):
        ranking_bars([])


def test_paired_difference_uses_dlnet_stats():
    baseline = [0.70, 0.71, 0.69, 0.70, 0.72]
    candidates = {
        "strong": [0.80, 0.82, 0.79, 0.81, 0.83],
        "worse": [0.60, 0.62, 0.59, 0.61, 0.63],
        "close": [0.705, 0.708, 0.692, 0.701, 0.719],
        "const_diff": [0.75, 0.76, 0.74, 0.75, 0.77],
    }
    fig = paired_difference(
        candidates, baseline, baseline_name="rf", noise_threshold=0.015, alpha=0.05
    )
    _check_figure(fig)
    data = fig.data()
    assert data["baseline_name"] == "rf"
    assert data["noise_threshold"] == pytest.approx(0.015)

    # Cross-check exact numbers against dlnet.stats
    raw_p = [stats.paired(candidates[k], baseline)["p"] for k in candidates]
    adj_p = stats.holm(raw_p)
    by_name = {c["name"]: c for c in data["comparisons"]}
    for (name, scores), p_adj in zip(candidates.items(), adj_p, strict=True):
        expected = stats.paired(scores, baseline)
        row = by_name[name]
        assert row["diff"] == pytest.approx(expected["diff"])
        assert row["p"] == (None if expected["p"] is None else pytest.approx(expected["p"]))
        assert row["p_adj"] == (None if p_adj is None else pytest.approx(p_adj))
        assert row["verdict"] == stats.verdict(expected["diff"], p_adj, alpha=0.05)

    assert "rf" in fig.caption
    assert "Holm" in fig.caption

    # Single-seed candidate (n=1 -> not tested) and noise_threshold=0
    fig_one = paired_difference({"only": [0.8]}, [0.7], baseline_name="base", noise_threshold=0.0)
    _check_figure(fig_one)
    assert fig_one.data()["comparisons"][0]["verdict"] == "not tested"

    with pytest.raises(ValueError, match="empty"):
        paired_difference({}, baseline)


def test_verdict_strip_all_states():
    base = {
        "best_reference": "random_forest",
        "val_margin": 0.08,
        "val_noise": 0.02,
        "test_margin": 0.06,
        "test_noise": 0.02,
        "beats_reference": True,
        "single_seed": False,
        "indicative_win": False,
        "leaky_split": False,
        "test_optimistic": False,
    }
    cases = [
        (base, "beats"),
        ({**base, "beats_reference": False, "val_margin": 0.01}, "no_win"),
        (
            {**base, "beats_reference": False, "single_seed": True, "indicative_win": True},
            "indicative_win",
        ),
        (
            {**base, "beats_reference": False, "single_seed": True, "indicative_win": False},
            "indicative_no_win",
        ),
        ({**base, "leaky_split": True, "beats_reference": False}, "leaky_split"),
        ({**base, "test_optimistic": True, "beats_reference": False}, "test_optimistic"),
    ]
    for v, expected_status in cases:
        fig = verdict_strip(v)
        _check_figure(fig)
        data = fig.data()
        assert data["status"] == expected_status
        assert data["best_reference"] == "random_forest"
        assert data["val_margin"] == pytest.approx(v["val_margin"])


def test_cd_diagram_demsar_2006_published_example():
    """Verify Friedman/Nemenyi CD diagram against Demsar (2006) Table 6 & Section 5.

    Demsar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets.
    JMLR 7:1-30, Table 6 (14 UCI datasets, 4 classifiers: C4.5, C4.5+m, C4.5+cf, C4.5+m+cf).
    Published values:
      Average ranks: C4.5 = 3.143, C4.5+m = 2.000, C4.5+cf = 2.893, C4.5+m+cf = 1.964
      chi2_F = 9.28, F_F = 3.69, CD(0.05) = 1.254, CD(0.10) = 1.118.
    """
    # Scores matching the exact Table 6 ranks of Demsar (2006) (14 datasets, 4 classifiers)
    scores = {
        "C4.5": [
            0.763,
            0.599,
            0.954,
            0.628,
            0.882,
            0.936,
            0.661,
            0.583,
            0.775,
            1.000,
            0.940,
            0.619,
            0.972,
            0.957,
        ],
        "C4.5+m": [
            0.768,
            0.591,
            0.971,
            0.661,
            0.888,
            0.931,
            0.668,
            0.583,
            0.838,
            1.000,
            0.962,
            0.666,
            0.981,
            0.978,
        ],
        "C4.5+cf": [
            0.771,
            0.590,
            0.968,
            0.654,
            0.886,
            0.916,
            0.609,
            0.563,
            0.866,
            1.000,
            0.965,
            0.614,
            0.975,
            0.946,
        ],
        "C4.5+m+cf": [
            0.798,
            0.569,
            0.967,
            0.654,
            0.898,
            0.931,
            0.685,
            0.625,
            0.875,
            1.000,
            0.962,
            0.669,
            0.975,
            0.970,
        ],
    }
    fig = cd_diagram(scores, alpha=0.05)
    _check_figure(fig)
    data = fig.data()
    assert data["n_datasets"] == 14
    assert data["k"] == 4
    ranks = data["avg_ranks"]
    assert ranks["C4.5"] == pytest.approx(3.143, abs=0.002)
    assert ranks["C4.5+m"] == pytest.approx(2.000, abs=0.002)
    assert ranks["C4.5+cf"] == pytest.approx(2.893, abs=0.002)
    assert ranks["C4.5+m+cf"] == pytest.approx(1.964, abs=0.002)
    assert data["chi2_f"] == pytest.approx(9.28, abs=0.05)
    assert data["f_f"] == pytest.approx(3.69, abs=0.05)
    assert data["cd"] == pytest.approx(1.254, abs=0.005)
    # Caveat required in caption
    assert "caveat" in fig.caption.lower() or "paired" in fig.caption.lower()

    # Check alpha = 0.10 published CD = 1.118
    fig10 = cd_diagram(scores, alpha=0.10)
    _check_figure(fig10)
    assert fig10.data()["cd"] == pytest.approx(1.118, abs=0.005)

    # Edge cases: lower is better, all-tied (F_F = None/0), validation errors
    tied = {"A": [1.0, 1.0, 1.0], "B": [1.0, 1.0, 1.0]}
    fig_tied = cd_diagram(tied, higher_is_better=False)
    _check_figure(fig_tied)
    assert fig_tied.data()["avg_ranks"] == {"A": 1.5, "B": 1.5}
    assert fig_tied.data()["chi2_f"] == pytest.approx(0.0)

    # All-strictly-separated 2 classifiers so chi2_f == N*(k-1) -> F_F is inf/None
    perfect = {"A": [0.9, 0.9, 0.9], "B": [0.1, 0.1, 0.1]}
    fig_perf = cd_diagram(perfect)
    _check_figure(fig_perf)
    assert fig_perf.data()["f_f"] is None

    with pytest.raises(ValueError, match="2 and 10"):
        cd_diagram({"only": [0.5, 0.6]})
    with pytest.raises(ValueError, match="alpha"):
        cd_diagram(tied, alpha=0.01)
    with pytest.raises(ValueError, match="same number"):
        cd_diagram({"A": [0.5, 0.6], "B": [0.5]})
    with pytest.raises(ValueError, match="at least 1"):
        cd_diagram({"A": [], "B": []})


def test_seed_variance_strip():
    data_in = {
        "afno": [0.81, 0.83, 0.82, 0.84],
        "resnet": [0.75, 0.79, 0.73, 0.77],
        "single": [0.70],
    }
    fig = seed_variance(data_in, metric="accuracy")
    _check_figure(fig)
    d = fig.data()
    assert len(d["models"]) == 3
    by_name = {m["name"]: m for m in d["models"]}
    assert by_name["afno"]["scores"] == [0.81, 0.83, 0.82, 0.84]
    assert by_name["afno"]["mean"] == pytest.approx(0.825)
    assert by_name["single"]["std"] == pytest.approx(0.0)
    assert "single" in fig.caption.lower() or "1 seed" in fig.caption.lower()

    with pytest.raises(ValueError, match="empty"):
        seed_variance({})
    with pytest.raises(ValueError, match="at least one"):
        seed_variance({"a": []})


def test_pareto_front_score_vs_params():
    points = [
        {"name": "tiny", "params": 10_000, "score": 0.72},
        {"name": "mid_good", "params": 50_000, "score": 0.85},
        {"name": "mid_dom", "params": 60_000, "score": 0.80},
        {"name": "big", "params": 200_000, "score": 0.88},
        {"name": "big_dom", "params": 250_000, "score": 0.87},
    ]
    fig = pareto_front(points, cost_key="params", score_key="score", metric="accuracy")
    _check_figure(fig)
    d = fig.data()
    assert d["pareto"] == ["tiny", "mid_good", "big"]
    assert len(d["points"]) == 5
    assert "3" in fig.caption

    # Lower is better (e.g. error)
    err_pts = [
        {"name": "a", "params": 100, "score": 0.20},
        {"name": "b", "params": 200, "score": 0.25},
        {"name": "c", "params": 300, "score": 0.10},
    ]
    fig2 = pareto_front(err_pts, higher_is_better=False, metric="error")
    _check_figure(fig2)
    assert fig2.data()["pareto"] == ["a", "c"]

    # Single-point front (millions of params exercises M tick formatting and len(front_xy) == 1)
    fig3 = pareto_front([{"name": "huge", "params": 2_500_000, "score": 0.91}])
    _check_figure(fig3)
    assert fig3.data()["pareto"] == ["huge"]

    with pytest.raises(ValueError, match="empty"):
        pareto_front([])


def test_learning_curves_and_budget_vs_score():
    curves = {
        "top1": [(1, 0.50), (2, 0.65), (4, 0.78), (8, 0.84)],
        "top2": [(1, 0.48), (2, 0.60), (4, 0.74), (8, 0.81)],
    }
    fig = learning_curves(curves, metric="val_accuracy", same_epoch=4)
    _check_figure(fig)
    d = fig.data()
    assert d["same_epoch"] == 4
    assert len(d["series"]) == 2
    assert d["series"][0]["epochs"] == [1, 2, 4, 8]
    assert d["series"][0]["values"] == [0.50, 0.65, 0.78, 0.84]
    assert "epoch 4" in fig.caption.lower()

    # Without same_epoch and single point
    fig_s = learning_curves({"only": [(1, 0.5)]})
    _check_figure(fig_s)
    assert fig_s.data()["same_epoch"] is None

    with pytest.raises(ValueError, match="empty"):
        learning_curves({})
    with pytest.raises(ValueError, match="at least one"):
        learning_curves({"empty": []})

    # Budget vs score
    b_series = {
        "hyperband": [(60.0, 0.70), (180.0, 0.79), (300.0, 0.84)],
        "random": [(60.0, 0.68), (180.0, 0.74), (300.0, 0.77)],
    }
    fig_b = budget_vs_score(b_series, budget_unit="seconds", metric="accuracy")
    _check_figure(fig_b)
    db = fig_b.data()
    assert db["budget_unit"] == "seconds"
    assert db["series"][0]["budgets"] == [60.0, 180.0, 300.0]
    assert db["series"][0]["scores"] == [0.70, 0.79, 0.84]
    assert "seconds" in fig_b.caption

    with pytest.raises(ValueError, match="empty"):
        budget_vs_score({})
    with pytest.raises(ValueError, match="at least one"):
        budget_vs_score({"x": []})
