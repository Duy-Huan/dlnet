"""The statistics over scenes of `dlnet benchmark suite` (dlnet/benchmark_suite_stats.py) against
scipy.stats and the worked examples of Demsar (JMLR 7, 2006)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats as sp

from dlnet import benchmark_suite_stats as bss

# Demsar 2006, Table 6: the AUC of C4.5, C4.5+m, C4.5+cf and C4.5+m+cf on 14 data sets.
# The row `voting` prints 0.975 twice with the ranks 2 and 3: they differ before the rounding.
DEMSAR = np.array([
    [0.763, 0.768, 0.771, 0.798], [0.599, 0.591, 0.590, 0.569], [0.954, 0.971, 0.968, 0.967],
    [0.628, 0.661, 0.654, 0.657], [0.882, 0.888, 0.886, 0.898], [0.936, 0.931, 0.916, 0.931],
    [0.661, 0.668, 0.609, 0.685], [0.583, 0.583, 0.563, 0.625], [0.775, 0.838, 0.866, 0.875],
    [1.000, 1.000, 1.000, 1.000], [0.940, 0.962, 0.965, 0.962], [0.619, 0.666, 0.614, 0.669],
    [0.972, 0.981, 0.9751, 0.975], [0.957, 0.978, 0.946, 0.970],
])  # fmt: skip


def test_the_worked_example_of_demsar():
    ranks = np.array([bss.ranks(row) for row in DEMSAR])
    assert ranks.mean(0) == pytest.approx([3.143, 2.000, 2.893, 1.964], abs=5e-4)
    f = bss.friedman(DEMSAR)
    assert f["chi2"] == pytest.approx(9.28, abs=0.005) and f["F"] == pytest.approx(3.69, abs=0.005)
    assert f["df"] == [3, 39] and f["scenes"] == 14 and f["methods"] == 4
    assert f["p"] == pytest.approx(float(sp.f.sf(f["F"], 3, 39)))
    # section 3.1.3, Table 2: C4.5 against C4.5+m, R+ = 93 and R- = 12, the two ties are shared
    w = bss.wilcoxon(DEMSAR[:, 1] - DEMSAR[:, 0])
    assert (w["plus"], w["minus"]) == (93.0, 12.0) and w["p"] < 0.05


def test_friedman_equals_scipy_without_ties():
    rng = np.random.default_rng(3)
    for n, k in ((6, 3), (8, 5), (12, 4)):
        x = rng.normal(size=(n, k)) + 0.3 * np.arange(k)
        f = bss.friedman(x)
        assert f["chi2"] == pytest.approx(sp.friedmanchisquare(*x.T).statistic)


def test_friedman_at_its_ends():
    same = np.arange(3.0)[None] + np.arange(6.0)[:, None]  # every scene gives the same order
    f = bss.friedman(same)
    assert f["F"] == math.inf and f["p"] == pytest.approx((1 / 6) ** 5)  # Conover 1999, sec. 5.8
    tied = bss.friedman(np.ones((6, 3)))
    assert tied["chi2"] == 0 and tied["p"] == 1.0


def test_wilcoxon_equals_scipy_and_the_enumeration():
    rng = np.random.default_rng(5)
    for n in (6, 9, 15):
        d = rng.normal(0.4, 1, n)
        assert bss.wilcoxon(d)["p"] == pytest.approx(sp.wilcoxon(d, method="exact").pvalue)
    d = np.array([0.1, 0.1, -0.2, 0.3, 0.0, 0.4, -0.1])  # ties and a zero: all sign patterns
    r = sp.rankdata(np.abs(d))
    low = min(bss.wilcoxon(d)["plus"], bss.wilcoxon(d)["minus"])
    move = r[d != 0]
    got = [sum(m for m, s in zip(move, signs, strict=True) if s) + r[d == 0].sum() / 2
           for signs in itertools.product((0, 1), repeat=len(move))]  # fmt: skip
    p = min(1.0, 2 * np.mean(np.array(got) <= low + 1e-9))
    assert bss.wilcoxon(d)["p"] == pytest.approx(p)
    assert bss.wilcoxon(np.zeros(6))["p"] == 1.0


def test_ranks_share_a_tie_and_put_the_best_first():
    assert bss.ranks([1.0, 3.0, 3.0, 2.0]) == [4.0, 1.5, 1.5, 3.0]


def _grid(scenes, conditions, methods, fill):
    return {(s, c): {m: fill(i, j, k) for k, m in enumerate(methods)}
            for i, s in enumerate(scenes) for j, c in enumerate(conditions)}  # fmt: skip


def test_the_unit_is_the_scene_and_few_scenes_have_no_p_value():
    methods = ["own", "edsr", "bicubic"]
    five = _grid("abcde", ("c1", "c2", "c3", "c4"), methods, lambda i, j, k: 30 - k + 0.1 * i)
    res = bss.over_scenes(five, methods)
    assert res["scenes"] == list("abcde") and res["friedman"] is None and res["wilcoxon"] == []
    assert "5 scenes" in res["note"] and "at least 6" in res["note"]
    assert res["mean_rank"] == {"own": 1.0, "edsr": 2.0, "bicubic": 3.0}
    assert '"p"' not in repr(res) and "'p'" not in repr(res)

    six = _grid("abcdef", ("c1", "c2"), methods, lambda i, j, k: 30 - k * (i + 1) + j)
    res = bss.over_scenes(six, methods)
    assert res["friedman"]["scenes"] == 6  # not the 12 cells
    assert [w["method"] for w in res["wilcoxon"]] == ["edsr", "bicubic"]
    assert res["wilcoxon"][0]["p"] == pytest.approx(2 / 64)
    assert res["wilcoxon"][0]["p_adj"] == pytest.approx(4 / 64)  # Holm over the two


def test_conditions_of_a_scene_are_averaged_before_the_ranks():
    cells = {("s", "a"): {"own": 1.0, "other": 2.0}, ("s", "b"): {"own": 9.0, "other": 3.0}}
    cells |= {(f"t{i}", c): {"own": 2.0, "other": 1.0} for i in range(5) for c in "ab"}
    res = bss.over_scenes(cells, ["own", "other"])
    assert res["friedman"]["scenes"] == 6 and res["wilcoxon"][0]["minus"] == 0.0


def test_a_scene_with_a_missing_score_is_left_out_and_named():
    cells = _grid("abcdefg", ("x", "y"), ["own", "edsr"], lambda i, j, k: float(i + j - k))
    cells[("c", "y")]["edsr"] = None
    res = bss.over_scenes(cells, ["own", "edsr"])
    assert res["left_out"] == ["c"] and "c" not in res["scenes"] and res["friedman"]["scenes"] == 6
    nothing = bss.over_scenes({("a", "x"): {"own": 1.0, "edsr": None}}, ["own", "edsr"])
    assert nothing["scenes"] == [] and nothing["mean_rank"] == {} and nothing["spread"] == {}
    alone = bss.over_scenes(_grid("abcdef", ("x",), ["own"], lambda i, j, k: 1.0), ["own"])
    assert alone["friedman"] is None and "one method" in alone["note"]


def test_the_rank_spread_over_the_conditions():
    order = {"mild": ("own", "edsr"), "heavy": ("edsr", "own")}
    cells = {(s, c): {m: -float(i) for i, m in enumerate(o)} for s in "ab" for c, o in order.items()}  # fmt: skip
    cells |= {(s, "same"): {"own": 2.0, "edsr": 1.0} for s in "ab"}
    res = bss.over_scenes(cells, ["own", "edsr"])
    assert res["spread"]["own"] == {"by_condition": {"mild": 1.0, "heavy": 2.0, "same": 1.0},
                                    "best": 1.0, "worst": 2.0, "spread": 1.0}  # fmt: skip
